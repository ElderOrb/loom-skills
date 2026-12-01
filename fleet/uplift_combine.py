"""Combine both DevLab device reports into one publication decision."""

import argparse
from pathlib import Path
import shutil

from uplift_qualify import DEVICES, card_lib, load, package_sha256, write


SHARED = ("schema", "baseline_repo", "baseline_revision", "baseline_sdk", "baseline_sdk_selector",
          "candidate_sdk", "candidate_sdk_selector", "generator_revision", "staging_repo",
          "staging_parent", "run", "run_url", "threshold_pct")


def combine(results, output):
    reports = {}
    packages = {}
    failures = []
    deferred = []
    for device in DEVICES:
        directory = results / device
        report = load(directory / "qualification.json")
        if report["device"] != device or report["verdict"] not in ("pass", "fail", "skip"):
            raise ValueError(f"{device}: invalid device qualification")
        reports[device] = report
        if report["verdict"] == "skip":   # the model does not fit this GPU: not a failure
            if report["gates"] or report["metrics"] or report["candidate_package_sha256"]:
                raise ValueError(f"{device}: a skipped GPU carries no evidence")
            continue
        if report["verdict"] == "fail" and report.get("mode") == "new":
            # Adding a GPU failed: the uplift of the GPUs the card covers still publishes, and this GPU is left as before.
            deferred.append(f"{device} not added: {report['summary']}")
            continue
        if report["verdict"] == "fail":
            failures.append(f"{device}: {report['summary']}")
        digests = (report["candidate_package_sha256"], report["candidate_programs_sha256"])
        if all(digests):
            package = directory / "package"
            if (package_sha256(package), card_lib.programs_sha256(package)) != digests:
                raise ValueError(f"{device}: package differs from the measured candidate")
            packages[device] = digests
        elif any(digests) or report["verdict"] == "pass":
            raise ValueError(f"{device}: incomplete candidate digests")

    first, second = (reports[device] for device in DEVICES)
    combined = {}
    for field in SHARED:
        if first[field] != second[field]:
            raise ValueError(f"device reports disagree on {field}")
        combined[field] = first[field]
    skipped = [device for device, r in reports.items() if r["verdict"] == "skip"]
    if len(skipped) + len(deferred) == len(reports):
        failures.append("The model fits none of the qualification GPUs.")
    if len(set(packages.values())) > 1:
        failures.append("The GPUs qualified different candidate packages.")
    for group in ("gates", "metrics"):   # a GPU not added keeps its evidence in device_results only
        combined[group] = {f"{device}/{name}": row for device, report in reports.items()
                           if not (report["verdict"] == "fail" and report.get("mode") == "new")
                           for name, row in report[group].items()}
    package_hash, programs_hash = next(iter(packages.values()), (None, None))
    combined.update(device_results=reports, candidate_package_sha256=package_hash,
                    candidate_programs_sha256=programs_hash, qualified_at=max(r["qualified_at"] for r in reports.values()),
                    verdict="fail" if failures else "pass",
                    deferred_gpus=deferred,
                    summary=" ".join(failures) if failures else " ".join([
                        "Every GPU the model fits passed qualification." if skipped or deferred
                        else "Both GPUs passed qualification.", *deferred]))
    output.mkdir(parents=True, exist_ok=True)
    if packages:
        shutil.copytree(results / next(iter(packages)) / "package", output / "package")
    write(output / "qualification.json", combined)
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = combine(args.results, args.output)
    print(result["summary"])
