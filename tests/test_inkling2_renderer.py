"""The inkling2 gate renderer (skills/loom-benchmark/scripts/renderers/inkling2/chat_probe.py) on image requests."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("inkling2_chat_probe", ROOT / "skills/loom-benchmark/scripts/renderers/inkling2/chat_probe.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)
CHAT = {"reasoning_effort_default": "high", "reasoning_instructions": {"none": "0", "high": "0.9"}}
EFFORT = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"


class ImagePartTests(unittest.TestCase):
    def test_each_part_is_its_own_block_and_the_image_is_the_media_marker(self):
        # control.loom: <|message_user|><|content_image|>IMAGE<|end_message|><|message_user|><|content_text|>Q<|end_message|>;
        # llama.cpp's mtmd writes <|content_image|> + the image rows for the marker
        want = EFFORT + "<|message_user|><__media__><|end_message|><|message_user|><|content_text|>What is it?<|end_message|>"
        marker = [{"role": "user", "content": "<__media__>What is it?"}]   # vision_golden.py's reference request
        parts = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}},
                                               {"type": "text", "text": "What is it?"}]}]
        self.assertEqual(cp.simulate(CHAT, marker, enable_thinking=False), want)
        self.assertEqual(cp.simulate(CHAT, parts, enable_thinking=False), want)

    def test_text_only_messages_are_unchanged(self):
        self.assertEqual(cp.simulate(CHAT, [{"role": "user", "content": "Hi"}], enable_thinking=False),
                         EFFORT + "<|message_user|><|content_text|>Hi<|end_message|>")


if __name__ == "__main__":
    unittest.main()
