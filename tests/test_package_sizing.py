"""fit.py's sizing of a built package from its own programs (loom-port-llm/starter/package_sizing.py)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
import package_sizing  # noqa: E402

# The storage ABI of a generated package, reduced: two KV planes over the pool, a drafter plane only while drafting,
# recurrent slots per row, and an opt-in allocation that stays off (config keys default to false).
STORAGE = """// KV geometry: 2 planes
func.def @allocation(%records: buffer, %slot: index, %bytes: i64, %clear: i64) {
  func.return
}

func.def public @llm_storage(%maximum: i64, %span_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64, %drafting: i64) -> (buffer) {
  %zero = scalar.constant 0 : i64
  %on2 = scalar.cmpi ne, %drafting, %zero : i64
  %c0i = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c2i = index.constant 2 : index
  %c3i = index.constant 3 : index
  %pos = scalar.constant 1024 : i64
  %planes = scalar.constant 2 : i64
  %plane = scalar.muli %pool, %pos : i64
  %kv = scalar.muli %plane, %planes : i64
  %slot = scalar.constant 1000 : i64
  %rec = scalar.muli %rows, %slot : i64
  %dpos = scalar.constant 256 : i64
  %draft = scalar.muli %pool, %dpos : i64
  %draft_on = scf.select %on2, %draft, %zero : i64
  scf.for %i = [%c0i to %c3i step %c1i] {
    func.call @allocation(%records, %i, %zero, %zero) : (buffer, index, i64, i64)
  }
  func.call @allocation(%records, %c0i, %kv, %zero) : (buffer, index, i64, i64)
  func.call @allocation(%records, %c1i, %rec, %zero) : (buffer, index, i64, i64)
  func.call @allocation(%records, %c2i, %draft_on, %zero) : (buffer, index, i64, i64)
  %logits = config.get @llm.logits : i1
  scf.if %logits {
    %big = scalar.constant 999999999 : i64
    func.call @allocation(%records, %c3i, %big, %zero) : (buffer, index, i64, i64)
  } else {
    %small = scalar.constant 7 : i64
    func.call @allocation(%records, %c3i, %small, %zero) : (buffer, index, i64, i64)
  }
  func.return %records : buffer
}
"""

LLM = """command.def @llm_prefill(%x: buffer) {
  %t = config.get @llm.tokens : index
  %w = index.constant 4096 : index
  %n = index.mul %t, %w : index
  %s = buffer.alloca<global> align(16) %n : buffer
}
"""


class PackageSizingTests(unittest.TestCase):
    def test_storage_evaluates_the_allocations_the_package_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "storage.loom"
            path.write_text(STORAGE)
            common = dict(maximum=64, span_capacity=64, context=4096, rows=4)
            on = package_sizing.storage_allocations(path, pool=1000, **common)
            off = package_sizing.storage_allocations(path, pool=1000, drafting=0, **common)
        self.assertEqual(on, {0: 2_048_000, 1: 4000, 2: 256_000, 3: 7})
        self.assertEqual(off[2], 0)

    def test_package_sizing_reads_weights_scratch_storage_and_kv_per_position(self):
        with tempfile.TemporaryDirectory() as folder:
            pkg = Path(folder)
            (pkg / "program").mkdir()
            (pkg / "program/storage.loom").write_text(STORAGE)
            (pkg / "program/llm.loom").write_text(LLM)
            (pkg / "model.json").write_text(json.dumps({
                "programs": {"source": {"inputs": [{"path": "program/storage.loom", "origin": "@document/program/storage.loom"}],
                                        "libraries": ["program/llm.loom"]}},
                "variants": {"gguf": {"services": {"chat": {"parameters": {
                    "model": {"files": [{"origin": "@checkpoint/m.gguf"}]},
                    "vision": {"files": [{"origin": "@checkpoint/mmproj.gguf"}]}}}}}},
                "presets": {"chat": {"variant": "gguf", "programs": "source",
                                     "execution": {"rows": 2, "context_capacity": 8192, "prefill_capacity": 512, "draft_depth": 3}}}}))
            (pkg / "model.json.lock").write_text(json.dumps({"files": [{"origin": "@checkpoint/m.gguf", "size": 5000},
                                                                       {"origin": "@checkpoint/mmproj.gguf", "size": 300}]}))
            (pkg / "llm_config.json").write_text(json.dumps({"context_length": 1048576, "draft": {"kind": "dflash"}}))
            z = package_sizing.package_sizing(str(pkg))
        self.assertEqual((z["weights_bytes"], z["mmproj_bytes"]), (5300, 300))
        self.assertEqual(z["scratch_bytes"], 512 * 4096)
        self.assertEqual(z["kv_bytes_per_position"], 2 * 1024 + 256)   # the target's planes and the drafter's
        self.assertEqual(z["recurrent_bytes"], 2 * 2 * 1000 + 7)     # 2 x rows slots (forks), as build.py counts them
        self.assertEqual(z["native_context"], 1048576)


if __name__ == "__main__":
    unittest.main()
