import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleet"))
import uplift_reuse as reuse

HEAD = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def record(repo="loom-fun/ggml-org-Flint-loom", verdict="pass", generator=HEAD, revision="a" * 40):
    return {"baseline_repo": repo, "verdict": verdict, "generator_revision": generator, "baseline_revision": revision}


class ReuseTests(unittest.TestCase):
    def test_refuses_another_model_or_baseline(self):
        self.assertIn("not loom-fun/x", reuse.reuse_refusal(record(), "loom-fun/x", main="HEAD"))
        self.assertIn("baseline", reuse.reuse_refusal(record(), "loom-fun/ggml-org-Flint-loom", "b" * 40, main="HEAD"))

    def test_refuses_a_failed_run(self):
        self.assertIn("did not pass", reuse.reuse_refusal(record(verdict="fail"), "loom-fun/ggml-org-Flint-loom", main="HEAD"))

    def test_refuses_an_unmerged_generator(self):
        self.assertIn("not on HEAD", reuse.reuse_refusal(record(generator="0" * 40), "loom-fun/ggml-org-Flint-loom", main="HEAD"))

    def test_rebuilt_model_needs_identical_programs_on_main(self):
        with patch.object(reuse, "same_programs", return_value=True) as same:
            self.assertIsNone(reuse.reuse_refusal(record(), "loom-fun/ggml-org-Flint-loom", main="HEAD"))
        self.assertEqual(same.call_args[0][:3], ("ggml-org-Flint-loom", HEAD, "HEAD"))
        with patch.object(reuse, "same_programs", return_value=False):
            self.assertIn("different programs", reuse.reuse_refusal(record(), "loom-fun/ggml-org-Flint-loom", main="HEAD"))

    def test_carried_model_needs_unchanged_carry_inputs(self):
        repo = "loom-fun/unsloth-Inkling-2-Mini-loom"
        with patch.object(reuse, "same_programs", side_effect=AssertionError("a carried model is not rebuilt")):
            self.assertIsNone(reuse.reuse_refusal(record(repo), repo, main="HEAD"))

    def test_changed_carry_inputs_measure_again(self):
        repo = "loom-fun/unsloth-Inkling-2-Mini-loom"
        before = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "HEAD", "--",
                                 "fleet/carried.json"], capture_output=True, text=True).stdout.strip()
        with patch.object(reuse, "QUALIFICATION_CODE", ("no/such/path",)), patch.object(reuse, "fleet_entry", return_value=None), \
                patch.object(reuse, "load", side_effect=lambda path: {"models": {"unsloth-Inkling-2-Mini-loom": ""}}):
            why = reuse.reuse_refusal(record(repo, generator=before + "~1"), repo, main="HEAD")
        self.assertIn("carry inputs changed", why)

    def test_changed_qualification_code_measures_again(self):
        first = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "HEAD", "--",
                                "fleet/uplift_qualify.py"], capture_output=True, text=True).stdout.strip()
        why = reuse.reuse_refusal(record(generator=first + "~1"), "loom-fun/ggml-org-Flint-loom", main="HEAD")
        self.assertIn("qualification code changed", why)

    def test_wrong_sdk_is_refused(self):
        rec = {**record(), "candidate_sdk": "0.3.0"}
        self.assertIn("SDK", reuse.reuse_refusal(rec, "loom-fun/ggml-org-Flint-loom", main="HEAD", sdk="0.4.0"))

    def test_config_compare_ignores_only_the_build_stamp(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.json", Path(folder) / "b.json"
            a.write_text(json.dumps({"eos_id": 1, "extra_eos_ids": [2], "generator": {"skills_commit": "x"}}))
            b.write_text(json.dumps({"eos_id": 1, "extra_eos_ids": [2], "generator": {"skills_commit": "y"}}))
            self.assertTrue(reuse.same_config(a, b))
            b.write_text(json.dumps({"eos_id": 1, "extra_eos_ids": [2, 3], "generator": {"skills_commit": "y"}}))
            self.assertFalse(reuse.same_config(a, b))

    def test_unbuildable_model_is_measured_again(self):
        repo = "loom-fun/some-unlisted-loom"
        self.assertIn("cannot be rebuilt", reuse.reuse_refusal(record(repo), repo, main="HEAD"))

    def test_workflow_skips_measurement_and_publishes_the_checked_run(self):
        workflow = (ROOT / ".github/workflows/devlab-uplift.yml").read_text()
        self.assertIn("if: inputs.from_run == ''", workflow)
        self.assertIn("run-id: ${{ inputs.from_run }}", workflow)
        self.assertIn("needs.reuse.result == 'success'", workflow)
        self.assertLess(workflow.index("uplift_reuse.py"), workflow.index("fleet/uplift_publish.py"))


if __name__ == "__main__":
    unittest.main()
