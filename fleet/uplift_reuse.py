#!/usr/bin/env python3
"""Publish a finished qualify-only uplift run instead of measuring again.

usage: uplift_reuse.py RESULT_DIR --repo loom-fun/NAME [--main REF] [--work DIR]

The method: qualify a fix on its branch with publish off, review, merge, then publish THAT run's combined result
(devlab-uplift.yml `from_run`). A second full DevLab qualification after the merge would measure the same package
again (1.5-2 h per model). Reuse is allowed only when main would publish the very package that was measured:

- the record passed, is for REPO, and its generator commit is in main's history (reviewed and merged);
- the code that judged the run (QUALIFICATION_CODE: plan, DevLab steps, gates) and the model's fleet inputs are
  unchanged between the generator commit and main;
- a rebuilt model (fleet/manifest.json): the generator commit (with its own fleet inputs) and main build identical
  programs, model.json and llm_config.json for this model (diff_fleet.py; a CPU-only build of one model, seconds);
- a carried model (fleet/carried.json): the carry inputs (the carried list and the SDK program migration) are
  identical between the generator commit and main;
- anything else (a catalog package): no reuse, run the uplift again.

The production revision the record names must still be production's head: uplift_publish.py checks that and refuses
otherwise. Exit 1 with the reason when reuse is not allowed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CARRY_INPUTS = ("fleet/carried.json", "skills/loom-migrate/scripts/sdk030_proposal_counts.py",
                "skills/loom-migrate/scripts/publish_epoch_pc.loom", "fleet/sdk_package.py")
# The code that judged the run (plan, DevLab steps, gates, comparison): a change after the run would judge differently.
QUALIFICATION_CODE = ("fleet/uplift_qualify.py", "fleet/uplift_combine.py", "fleet/gpu_scope.json", ".github/scripts/devlab_perf.sh",
                      ".github/scripts/devlab_uplift.sh", ".github/scripts/ab_jobs.py", ".github/scripts/device_jobs.py",
                      ".github/scripts/logits_check.py", ".github/devlab", "skills/loom-benchmark/scripts")
# Built package files the host reads besides programs and model.json; the build stamp itself differs by commit.
CONFIG_STAMPS = ("generator", "sdk")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def fleet_entry(ref, slug):
    """SLUG's fleet/manifest.json entry at REF (None when absent)."""
    r = git("show", f"{ref}:fleet/manifest.json")
    return json.loads(r.stdout)["models"].get(slug) if r.returncode == 0 else None


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_config(a, b):
    """llm_config.json of two builds, equal apart from the build stamp (stop tokens, chat dialect, draft, resolved ...)."""
    strip = lambda path: {k: v for k, v in load(path).items() if k not in CONFIG_STAMPS}
    return strip(a) == strip(b)


def same_programs(slug, generator, main, work):
    """True when SLUG builds identical programs, model.json and llm_config.json at GENERATOR (with that commit's own
    fleet inputs: manifest entry, kit, fleet/<slug>/) and at MAIN."""
    for side, ref, own in (("measured", generator, ["--own-inputs"]), ("main", main, [])):
        r = subprocess.run([sys.executable, str(ROOT / "fleet/build_fleet.py"), "--ref", ref, "--slugs", slug,
                            "--out", str(work / side), "--jobs", "1", *own], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"build_fleet.py --ref {ref} failed: {(r.stdout + r.stderr)[-400:]}")
    report = work / "diff.json"
    r = subprocess.run([sys.executable, str(ROOT / "fleet/diff_fleet.py"), str(work / "measured"), str(work / "main"),
                        "--models", slug, "--json", str(report)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"diff_fleet.py failed: {(r.stdout + r.stderr)[-400:]}")
    diff = load(report)
    return (not diff["models"] and slug in diff["untouched"]
            and same_config(work / "measured" / slug / "llm_config.json", work / "main" / slug / "llm_config.json"))


def reuse_refusal(record, repo, revision=None, main="origin/main", work=None, sdk=None):
    """Why RECORD (a combined qualification.json) must not be published from main without measuring again, or None."""
    if record.get("baseline_repo") != repo:
        return f"the run qualified {record.get('baseline_repo')}, not {repo}"
    if revision and record.get("baseline_revision") != revision:
        return f"the run measured baseline {record.get('baseline_revision')}, not {revision}"
    if sdk and record.get("candidate_sdk") != sdk:
        return f"the run qualified SDK {record.get('candidate_sdk')}, not {sdk}"
    if record.get("verdict") != "pass":
        return "the run did not pass; only a passing qualification is published from a finished run"
    generator = record.get("generator_revision") or ""
    if git("merge-base", "--is-ancestor", generator, main).returncode:
        return f"the measured generator commit {generator[:12]} is not on {main} (merge the reviewed PR first)"
    if git("diff", "--quiet", generator, main, "--", *QUALIFICATION_CODE).returncode:
        changed = git("diff", "--name-only", generator, main, "--", *QUALIFICATION_CODE).stdout.split()
        return f"the qualification code changed after the run ({', '.join(changed[:5])}): measure again"
    slug = repo.split("/", 1)[1]
    if git("diff", "--quiet", generator, main, "--", f"fleet/{slug}").returncode or \
            fleet_entry(generator, slug) != fleet_entry(main, slug):
        return f"the fleet inputs of {slug} (fleet/manifest.json entry or fleet/{slug}/) changed after the run"
    carried = load(ROOT / "fleet/carried.json") if (ROOT / "fleet/carried.json").exists() else {}
    if slug in (carried.get("models") or carried):
        if git("diff", "--quiet", generator, main, "--", *CARRY_INPUTS).returncode:
            return f"the carry inputs changed between {generator[:12]} and {main}"
        return None
    if slug not in load(ROOT / "fleet/manifest.json")["models"]:
        return f"{slug} is neither in fleet/manifest.json nor carried: its package cannot be rebuilt to compare"
    with tempfile.TemporaryDirectory(dir=work) as folder:
        if not same_programs(slug, generator, main, Path(folder)):
            return f"main builds different programs for {slug} than the measured commit {generator[:12]}"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("result", type=Path, help="the run's uplift-result artifact (qualification.json, package/)")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", help="the production baseline commit the dispatch names")
    parser.add_argument("--sdk", help="the candidate SDK the dispatch names")
    parser.add_argument("--main", default="origin/main")
    parser.add_argument("--work", type=Path, default=None, help="scratch directory for the two builds")
    a = parser.parse_args(argv)
    why = reuse_refusal(load(a.result / "qualification.json"), a.repo, a.revision, a.main, a.work, a.sdk)
    if why:
        print(f"cannot publish the finished run: {why}", file=sys.stderr)
        return 1
    print(f"{a.repo}: main publishes the measured package; reusing the run's qualification")
    return 0


if __name__ == "__main__":
    sys.exit(main())
