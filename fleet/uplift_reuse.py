#!/usr/bin/env python3
"""Publish a finished qualify-only uplift run instead of measuring again.

usage: uplift_reuse.py RESULT_DIR --repo loom-fun/NAME [--main REF] [--work DIR]

The method: qualify a fix on its branch with publish off, review, merge, then publish THAT run's combined result
(devlab-uplift.yml `from_run`). A second full DevLab qualification after the merge would measure the same package
again (1.5-2 h per model). Reuse is allowed only when main would publish the very package that was measured:

- the record passed, is for REPO, and its generator commit is in main's history (reviewed and merged);
- a rebuilt model (fleet/manifest.json): build_fleet.py programs of the generator commit and of main are identical
  for this model (diff_fleet.py; a CPU-only build of one model, seconds);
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
                "skills/loom-migrate/scripts/publish_epoch_pc.loom")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_programs(slug, generator, main, work):
    """True when build_fleet.py builds identical programs and model.json for SLUG at GENERATOR and at MAIN."""
    for side, ref in (("measured", generator), ("main", main)):
        r = subprocess.run([sys.executable, str(ROOT / "fleet/build_fleet.py"), "--ref", ref, "--slugs", slug,
                            "--out", str(work / side), "--jobs", "1"], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"build_fleet.py --ref {ref} failed: {(r.stdout + r.stderr)[-400:]}")
    report = work / "diff.json"
    r = subprocess.run([sys.executable, str(ROOT / "fleet/diff_fleet.py"), str(work / "measured"), str(work / "main"),
                        "--models", slug, "--json", str(report)], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"diff_fleet.py failed: {(r.stdout + r.stderr)[-400:]}")
    diff = load(report)
    return not diff["models"] and slug in diff["untouched"]


def reuse_refusal(record, repo, revision=None, main="origin/main", work=None):
    """Why RECORD (a combined qualification.json) must not be published from main without measuring again, or None."""
    if record.get("baseline_repo") != repo:
        return f"the run qualified {record.get('baseline_repo')}, not {repo}"
    if revision and record.get("baseline_revision") != revision:
        return f"the run measured baseline {record.get('baseline_revision')}, not {revision}"
    if record.get("verdict") != "pass":
        return "the run did not pass; only a passing qualification is published from a finished run"
    generator = record.get("generator_revision") or ""
    if git("merge-base", "--is-ancestor", generator, main).returncode:
        return f"the measured generator commit {generator[:12]} is not on {main} (merge the reviewed PR first)"
    slug = repo.split("/", 1)[1]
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
    parser.add_argument("--main", default="origin/main")
    parser.add_argument("--work", type=Path, default=None, help="scratch directory for the two builds")
    a = parser.parse_args(argv)
    why = reuse_refusal(load(a.result / "qualification.json"), a.repo, a.revision, a.main, a.work)
    if why:
        print(f"cannot publish the finished run: {why}", file=sys.stderr)
        return 1
    print(f"{a.repo}: main publishes the measured package; reusing the run's qualification")
    return 0


if __name__ == "__main__":
    sys.exit(main())
