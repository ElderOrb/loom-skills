import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleet"))
import uplift_reuse as reuse

GEN = "c" * 40
MERGED = lambda sha: [{"merged_at": "2026-12-01T00:00:00Z", "base": {"ref": "main"}, "head": {"sha": sha}}]
NONE = lambda sha: []
OFF_MAIN = lambda sha: False


def record(repo="loom-fun/ggml-org-Flint-loom", verdict="pass", generator=GEN, revision="a" * 40, sdk="0.3.0"):
    return {"baseline_repo": repo, "verdict": verdict, "generator_revision": generator, "baseline_revision": revision,
            "candidate_sdk": sdk}


class ReuseTests(unittest.TestCase):
    repo = "loom-fun/ggml-org-Flint-loom"

    def test_merged_pr_head_is_published(self):
        self.assertIsNone(reuse.reuse_refusal(record(), self.repo, "a" * 40, "0.3.0", pulls=MERGED, main_commit=OFF_MAIN))

    def test_a_commit_of_main_itself_is_published(self):
        # e.g. a publishing run dispatched from main that qualified but failed to publish
        self.assertIsNone(reuse.reuse_refusal(record(), self.repo, pulls=NONE, main_commit=lambda sha: True))

    def test_refuses_another_model_baseline_or_sdk(self):
        self.assertIn("not loom-fun/x", reuse.reuse_refusal(record(), "loom-fun/x", pulls=MERGED, main_commit=OFF_MAIN))
        self.assertIn("baseline", reuse.reuse_refusal(record(), self.repo, "b" * 40, pulls=MERGED))
        self.assertIn("SDK", reuse.reuse_refusal(record(), self.repo, sdk="0.4.0", pulls=MERGED))

    def test_refuses_a_failed_run(self):
        self.assertIn("did not pass", reuse.reuse_refusal(record(verdict="fail"), self.repo, pulls=MERGED))

    def test_refuses_a_commit_that_is_not_a_merged_pr_head(self):
        # an intermediate commit of a merged branch, a push after the run, or an unmerged PR
        self.assertIn("not the head of a merged pull request",
                      reuse.reuse_refusal(record(), self.repo, pulls=NONE, main_commit=OFF_MAIN))

    def test_lookup_keeps_only_merged_heads_into_main(self):
        rows = [{"merged_at": None, "base": {"ref": "main"}, "head": {"sha": GEN}},
                {"merged_at": "x", "base": {"ref": "other"}, "head": {"sha": GEN}},
                {"merged_at": "x", "base": {"ref": "main"}, "head": {"sha": "d" * 40}}]
        import json
        from unittest.mock import patch
        with patch.object(reuse.subprocess, "run") as run:
            run.return_value.returncode, run.return_value.stdout = 0, json.dumps(rows)
            self.assertEqual(reuse.merged_pulls(GEN), [])

    def test_workflow_skips_measurement_and_publishes_the_checked_run(self):
        workflow = (ROOT / ".github/workflows/devlab-uplift.yml").read_text()
        self.assertIn("if: inputs.from_run == ''", workflow)
        self.assertIn("run-id: ${{ inputs.from_run }}", workflow)
        self.assertIn("needs.reuse.result == 'success'", workflow)
        self.assertLess(workflow.index("uplift_reuse.py"), workflow.index("fleet/uplift_publish.py"))


if __name__ == "__main__":
    unittest.main()
