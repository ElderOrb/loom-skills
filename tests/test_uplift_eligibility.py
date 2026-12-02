import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fleet"))
import uplift_eligibility as eligibility

LLM = {"presets": {"chat": {"service": "chat"}}, "services": {"chat": {"kind": "text"}}}
IMAGE = {"presets": {"image-1mp": {"service": "render"}},
         "services": {"render": {"kind": "image"}, "chat": {"kind": "text"}}}


class EligibilityTests(unittest.TestCase):
    def test_llm_package_is_eligible(self):
        self.assertIsNone(eligibility.ineligible("ggml-org-Flint-loom", {"model.json", "llm_config.json"}, LLM))

    def test_image_packages_are_not_uplifted(self):
        # Real-ESRGAN / Z-Image / FLUX: model.json without llm_config.json
        self.assertIn("not an LLM package", eligibility.ineligible("xinntao-Real-ESRGAN-x4plus-loom", {"model.json"},
                                                                   {"presets": {"x": {"service": "image"}},
                                                                    "services": {"image": {"kind": "image"}}}))
        # SenseNova: an llm_config.json, but the default preset renders images
        self.assertIn("serves image service", eligibility.ineligible("SenseNova-U1.6-MoT-R9700-loom",
                                                                     {"model.json", "llm_config.json"}, IMAGE))

    def test_gguf_repos_are_not_loom_packages(self):
        files = {"README.md", "granite-vision-5.0-4b-Q4_K_M.gguf", "mmproj-granite-vision-5.0-4b-F16.gguf"}
        self.assertIn("not a Loom package", eligibility.ineligible("granite-vision-5.0-4b-GGUF", files))

    def test_excluded_repos_are_refused_with_the_reason(self):
        for slug in eligibility.excluded():
            self.assertIn("excluded", eligibility.ineligible(slug, {"model.json", "llm_config.json"}, LLM))
        self.assertIn("Inkling-2-Mini-intuit-dspark-GGUF", eligibility.excluded())
        self.assertIn("thinkingmachines-TML-d24-varloop-research-loom", eligibility.excluded())

    def test_workflow_refuses_before_planning(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/devlab-uplift.yml").read_text()
        self.assertLess(workflow.index("uplift_eligibility.py"), workflow.index("uplift_qualify.py plan"))


if __name__ == "__main__":
    unittest.main()
