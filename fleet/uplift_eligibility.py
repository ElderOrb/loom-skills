#!/usr/bin/env python3
"""Which loom-fun repos the SDK uplift considers: Loom LLM packages that are not excluded.

usage: uplift_eligibility.py REPO_OR_SLUG...   exit 1 (with the reason) when any is not eligible
       uplift_eligibility.py --list            every eligible repo of loom-fun, one per line

An uplift re-qualifies a Loom package (model.json; GGUF and source repos have none) that is an LLM chat package (llm_config.json, a default preset serving a text service) against
DevLab's chat gates. Image packages, and repos listed in fleet/uplift_exclude.json (owner decisions), are refused
before planning, so the workflow neither runs DevLab jobs for them nor files an uplift issue.
"""
import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
ORG = "loom-fun"


def excluded():
    return json.loads((ROOT / "fleet/uplift_exclude.json").read_text(encoding="utf-8"))["repos"]


def get_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def default_service_kind(model):
    """The kind of the service model.json's first (default) preset serves, e.g. "text" or "image"."""
    presets = model.get("presets") or {}
    if not presets:
        return None
    service = next(iter(presets.values())).get("service")
    return ((model.get("services") or {}).get(service) or {}).get("kind")


def ineligible(slug, files, model=None):
    """Why the uplift must not consider the repo SLUG (its file names FILES, its model.json MODEL), or None."""
    if slug in excluded():
        return f"excluded by fleet/uplift_exclude.json: {excluded()[slug]}"
    if "model.json" not in files:
        # A GGUF or source-weights repo (granite-vision-5.0-4b-GGUF): no Loom package to re-qualify.
        return "not a Loom package (no model.json): GGUF and source repos are not uplifted"
    kind = default_service_kind(model or {})
    if "llm_config.json" not in files or kind != "text":
        return f"not an LLM package (default preset serves {kind or 'no'} service): the uplift qualifies chat models only"
    return None


def check(repo):
    slug = repo.removeprefix(f"{ORG}/")
    info = get_json(f"{HF}/api/models/{ORG}/{slug}")
    files = {s["rfilename"] for s in info.get("siblings", [])}
    model = get_json(f"{HF}/{ORG}/{slug}/resolve/{info['sha']}/model.json") if "model.json" in files else None
    return ineligible(slug, files, model)


def eligible_repos():
    url = f"{HF}/api/models?" + urlencode([("author", ORG), ("limit", 1000), ("expand[]", "siblings")])
    for entry in get_json(url):
        files = {s["rfilename"] for s in entry.get("siblings", [])}
        if "model.json" in files and check(entry["id"]) is None:
            yield entry["id"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repos", nargs="*", help="loom-fun/NAME or NAME")
    parser.add_argument("--list", action="store_true", help="print every eligible loom-fun repo")
    a = parser.parse_args(argv)
    if a.list:
        for repo in sorted(eligible_repos()):
            print(repo)
        return 0
    failed = 0
    for repo in a.repos:
        why = check(repo)
        if why:
            print(f"{repo}: not eligible for an SDK uplift: {why}", file=sys.stderr)
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
