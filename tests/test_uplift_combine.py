import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fleet"))
import uplift_combine as uplift
from uplift_qualify import load, report, skip_report, write
from uplift_publish import qualification_record, validate_devices


class CombinedQualificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def evidence(self, device, *, regression=False, build=True, program="same", revision="a" * 40):
        directory = self.root / device
        package = directory / "package" if build else None
        if package:
            (package / "program").mkdir(parents=True)
            (package / "program/main.loom").write_text(program)
        request = dict.fromkeys(uplift.SHARED)
        request.update(schema=1, device=device, baseline_revision=revision, generator_revision="b" * 40,
                       baseline_repo="loom-fun/test", baseline_sdk="0.2.0", candidate_sdk="0.3.0")
        row = {"old": 100, "new": 90 if regression else 101, "status": "regression" if regression else "pass"}
        record = report(request, gates={"chat": {"status": "pass"}}, metrics={"decode": row}, package=package)
        write(directory / "qualification.json", record)

    def skipped(self, device):
        request = dict.fromkeys(uplift.SHARED)
        request.update(schema=1, device=device, baseline_revision="a" * 40, generator_revision="b" * 40,
                       baseline_repo="loom-fun/test", baseline_sdk="0.2.0", candidate_sdk="0.3.0")
        write(self.root / device / "qualification.json", skip_report(request, 41_000_000_000))

    def test_gpu_the_model_does_not_fit_is_skipped_not_failed(self):
        self.evidence("strix-halo")
        self.skipped("radeon-r9700")
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(set(result["metrics"]), {"strix-halo/decode"})
        validate_devices(result, [result["candidate_programs_sha256"], result["candidate_package_sha256"]])

    def test_model_that_fits_no_gpu_fails(self):
        for device in uplift.DEVICES:
            self.skipped(device)
        self.assertEqual(uplift.combine(self.root, self.root / "out")["verdict"], "fail")

    def test_out_of_scope_gpu_is_skipped_with_its_reason(self):
        self.evidence("strix-halo")
        request = dict.fromkeys(uplift.SHARED)
        request.update(schema=1, device="radeon-r9700", baseline_revision="a" * 40, generator_revision="b" * 40,
                       baseline_repo="loom-fun/test", baseline_sdk="0.2.0", candidate_sdk="0.3.0")
        write(self.root / "radeon-r9700/qualification.json", skip_report(request, reason="owner: low priority"))
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "pass")
        validate_devices(result, [result["candidate_programs_sha256"], result["candidate_package_sha256"]])

    def test_failing_new_gpu_does_not_block_the_uplift_of_covered_gpus(self):
        self.evidence("strix-halo")
        self.evidence("radeon-r9700", regression=True)
        report = load(self.root / "radeon-r9700/qualification.json")
        report["mode"] = "new"
        write(self.root / "radeon-r9700/qualification.json", report)
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(set(result["metrics"]), {"strix-halo/decode"})
        self.assertIn("radeon-r9700 not added", result["summary"])
        validate_devices(result, [result["candidate_programs_sha256"], result["candidate_package_sha256"]])

    def test_both_pass_on_identical_package(self):
        for device in uplift.DEVICES:
            self.evidence(device)
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(qualification_record(result)["target_repo"], "loom-fun/test")
        self.assertEqual(set(result["metrics"]), {"strix-halo/decode", "radeon-r9700/decode"})
        self.assertTrue((self.root / "out/package/program/main.loom").is_file())

    def test_r9700_regression_routes_to_staging(self):
        self.evidence("strix-halo")
        self.evidence("radeon-r9700", regression=True)
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(qualification_record(result)["target_repo"], "loom-fun-staging/test")
        self.assertIn("radeon-r9700", result["summary"])

    def test_different_packages_cannot_pass(self):
        for device in uplift.DEVICES:
            self.evidence(device, program=device)
        self.assertEqual(uplift.combine(self.root, self.root / "out")["verdict"], "fail")

    def test_failed_strix_build_can_stage_r9700_candidate(self):
        self.evidence("strix-halo", build=False)
        self.evidence("radeon-r9700")
        result = uplift.combine(self.root, self.root / "out")
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(result["candidate_package_sha256"],
                         result["device_results"]["radeon-r9700"]["candidate_package_sha256"])

    def test_mismatched_baseline_is_rejected(self):
        self.evidence("strix-halo")
        self.evidence("radeon-r9700", revision="b" * 40)
        with self.assertRaisesRegex(ValueError, "baseline_revision"):
            uplift.combine(self.root, self.root / "out")
