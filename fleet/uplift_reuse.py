#!/usr/bin/env python3
"""Publish a finished qualify-only uplift run instead of measuring again.

usage: uplift_reuse.py RESULT_DIR --repo loom-fun/NAME [--revision SHA] [--sdk X.Y.Z]

The method: qualify a fix's final commit on its PR branch with publish off, review, merge, then publish THAT run's
combined result (devlab-uplift.yml `from_run`) instead of qualifying the same package again from main (1.5-2 h per
model). Reuse is allowed only when the measured commit is exactly what was reviewed and merged: the record's generator
commit must be the head commit of a merged pull request into main, or a commit of main's own (first-parent) history,
such as a publishing run dispatched from main whose publication failed after it qualified. The card then cites that reviewed commit, and
publishing the run is what a publishing run at merge time would have published. Any push after the measured run
changes the head, so reuse is refused and the model is measured again.

The record must also have passed, be for REPO, and name the dispatched production revision and SDK; uplift_publish.py
refuses on its own when production's head moved since the run, and checks the package against the record's digests.
Exit 1 with the reason when reuse is not allowed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

GITHUB_REPO = "loom-fun/loom-skills"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def merged_pulls(sha):
    """The pull requests whose head commit is SHA and that were merged into main."""
    r = subprocess.run(["gh", "api", f"repos/{GITHUB_REPO}/commits/{sha}/pulls"], capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"GitHub lookup of {sha[:12]} failed: {r.stderr.strip()[-300:]}")
    return [p for p in json.loads(r.stdout)
            if p.get("merged_at") and p["base"]["ref"] == "main" and p["head"]["sha"] == sha]


def on_main(sha):
    """True when SHA is a commit of main's own history (a merge or a commit made on main), which was reviewed when it
    landed; an intermediate commit of a merged branch is not."""
    r = subprocess.run(["git", "rev-list", "--first-parent", "origin/main"], capture_output=True, text=True)
    return r.returncode == 0 and sha in r.stdout.split()


def reuse_refusal(record, repo, revision=None, sdk=None, pulls=merged_pulls, main_commit=on_main):
    """Why RECORD (a combined qualification.json) must not be published without measuring again, or None."""
    if record.get("baseline_repo") != repo:
        return f"the run qualified {record.get('baseline_repo')}, not {repo}"
    if revision and record.get("baseline_revision") != revision:
        return f"the run measured baseline {record.get('baseline_revision')}, not {revision}"
    if sdk and record.get("candidate_sdk") != sdk:
        return f"the run qualified SDK {record.get('candidate_sdk')}, not {sdk}"
    if record.get("verdict") != "pass":
        return "the run did not pass; only a passing qualification is published from a finished run"
    generator = record.get("generator_revision") or ""
    if not main_commit(generator) and not pulls(generator):
        return (f"the measured commit {generator[:12]} is not the head of a merged pull request into main: "
                "the reviewed code differs from the measured code (a push after the run, or not merged yet)")
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("result", type=Path, help="the run's uplift-result artifact (qualification.json, package/)")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", help="the production baseline commit the dispatch names")
    parser.add_argument("--sdk", help="the candidate SDK the dispatch names")
    a = parser.parse_args(argv)
    try:
        why = reuse_refusal(load(a.result / "qualification.json"), a.repo, a.revision, a.sdk)
    except (OSError, KeyError, ValueError) as error:
        why = str(error)
    if why:
        print(f"cannot publish the finished run: {why}", file=sys.stderr)
        return 1
    print(f"{a.repo}: the measured commit is the merged, reviewed PR head; publishing the run's qualification")
    return 0


if __name__ == "__main__":
    sys.exit(main())
