"""starter/vt_pages.py: the listed split kernel of a paged V^T program reads V from the V^T page."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
import vt_pages  # noqa: E402


def program(store_vt):
    consts = "".join(f"  %c{i}u = index.constant {i} : index\n" for i in range(16))
    keys = "".join(
        f"      %ko{i} = index.add %kb_off, %kd{i} : offset\n"
        f"      %vo{i} = index.add %ko{i}, %plane_stride : offset\n"
        f"      %vc{i} = buffer.view %arena[%vo{i}] : buffer -> view<2x32x8xf16>\n"
        f"      %vh{i} = vector.load %vc{i}[%kv_head, %lane, %c0] : view<2x32x8xf16> -> vector<8xf16>\n" for i in range(16))
    store = "view<2x256x16xf16>" if store_vt else "view<2x256xf16>"
    return (f'kernel.def export("g_qk_rope_store") @g_qk_rope_store(%t: index) {{\n}} launch() {{\n'
            f"        %v_cache = buffer.view %arena[%v_offset] : buffer -> {store}\n  kernel.return\n}}\n"
            f'kernel.def export("g16_attention_split_listed") @g16_attention_split_listed(%b: buffer) {{\n}} launch() {{\n'
            f"  %cU = index.constant 16 : index\n{consts}"
            f"    scf.for %j = [%lo_al to %hi_abs step %cU] {{\n"
            f"      %kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : (buffer) -> (offset)\n"
            f"{keys}    }}\n  kernel.return\n}}\n")


class VtPagesTests(unittest.TestCase):
    def test_position_major_program_is_unchanged(self):
        text = program(False)
        self.assertIsNone(vt_pages.is_vt(text))
        self.assertEqual(vt_pages.fix_listed(text), text)

    def test_vt_program_reads_every_key_from_the_page(self):
        text = program(True)
        self.assertEqual(vt_pages.is_vt(text), (2, 256))
        fixed = vt_pages.fix_listed(text)
        self.assertNotIn("view<2x32x8xf16>", fixed)
        self.assertEqual(len(re.findall(r"vector\.load %vtl_page\[%kv_head, %vtl_d\d, %c0\]", fixed)), 8)
        for i in range(16):
            self.assertIn(f"%vh{i} = vector.from_elements " + ", ".join(f"%vtl_x{i}_{e}" for e in range(8)), fixed)
        self.assertEqual(vt_pages.fix_listed(fixed), fixed)


if __name__ == "__main__":
    unittest.main()
