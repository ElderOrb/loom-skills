"""Catalog guards for the qwen4exp example: IQ4_NL semantics and weight-row strides.

These catch the class of bug that compiles and links cleanly but computes wrong
numbers: a nibble split that skips the nonlinear kvalues codebook, and a declared
weight view whose row stride disagrees with the block layout the kernel walks.

Reference constants:
  block_iq4_nl  = 18 B, 32 values, kvalues_iq4nl = (-127 .. 113)
  block_q4_K    = 144 B, 256 values
  block_q6_K    = 210 B, 256 values
"""
import io
import os
import re
import unittest

CATALOG = os.path.join(
    os.path.dirname(__file__), "..", "skills", "loom-port-llm", "reference",
    "qwen4exp-example", "catalog", "program")

KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10,
           1, 13, 25, 38, 53, 69, 89, 113]

BLOCKS = {
    "iq4_nl": (32, 18),
    "q8_0": (32, 34),
    "q5_1": (32, 24),
    "q5_k": (256, 176),
    "q4_k": (256, 144),
    "q6_k": (256, 210),
}

# name -> (contraction width, GGML format of that row in the target file)
EXPERT_ROWS = [
    ("ffn_down_exps", 640, "iq4_nl"),
    ("ffn_gate_exps", 2560, "q4_k"),
    ("ffn_up_exps", 2560, "q4_k"),
]

# Shared experts use a different mix: Q6_K gate/up, Q8_0 down. Gate/up store
# 640 rows contracting 2560 values; down stores 2560 rows contracting 640, so
# the row count differs between the two shapes.
# name -> (rows, contraction width, GGML format)
SHARED_ROWS = [
    ("ffn_gate_shexp", 640, 2560, "q6_k"),
    ("ffn_up_shexp", 640, 2560, "q6_k"),
    ("ffn_down_shexp", 2560, 640, "q8_0"),
]

DECODERS = ("vector.table.lookup", "ggml_iq4_nl_block", "ggml_q5_1_unpack",
            "ggml_q4_k", "ggml_q5_k", "ggml_q8_0")


def read(rel):
    with io.open(os.path.join(CATALOG, rel), encoding="utf-8") as f:
        return f.read()


def load(path):
    with io.open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def loom_files():
    for root, dirs, files in os.walk(CATALOG):
        for f in sorted(files):
            if f.endswith(".loom"):
                p = os.path.join(root, f)
                yield os.path.relpath(p, CATALOG), p


class Iq4NlSemantics(unittest.TestCase):
    def test_nibble_split_reaches_a_codebook(self):
        """A raw 0..15 nibble is an index, never a value: it must be decoded."""
        checked = 0
        for rel, path in loom_files():
            lines = load(path).splitlines()
            for i, line in enumerate(lines):
                if not ("splati 15" in line and "i8" in line):
                    continue
                window = "\n".join(lines[i:i + 10])
                if "vector.andi" not in window or "vector.shrui" not in window:
                    continue
                checked += 1
                self.assertTrue(
                    any(d in window for d in DECODERS),
                    f"{rel}:{i + 1}: nibble split uses raw 0..15 values with no codebook")
        self.assertGreater(checked, 0, "no nibble split found; the guard is stale")

    def test_inline_codebook_equals_kvalues(self):
        for rel, path in loom_files():
            txt = load(path)
            for m in re.finditer(r"%\w+ = vector\.constanti \[([^\]]+)\]", txt):
                got = [int(x.strip()) for x in m.group(1).split(",")]
                self.assertEqual(got, KVALUES, f"{rel}: 16-entry constant is not kvalues_iq4nl")

    def test_motif_codebook_equals_kvalues(self):
        motif = read(os.path.join("shared", "motif", "format", "ggml", "iq4_nl.loom"))
        m = re.search(r"%codebook = vector\.constanti \[([^\]]+)\]", motif)
        self.assertIsNotNone(m, "iq4_nl motif has no %codebook")
        got = [int(x.strip()) for x in m.group(1).split(",")]
        self.assertEqual(got, KVALUES)


class WeightRowStrides(unittest.TestCase):
    def test_declared_views_match_block_layout(self):
        dispatch = read(os.path.join("dispatch", "experts.loom"))
        for name, width, fmt in EXPERT_ROWS:
            values, size = BLOCKS[fmt]
            blocks = width // values
            pat = r'\.' + name + r'\.weight"\[%layer\] : view<512x\d+x(\d+)x(\d+)xi8>'
            m = re.search(pat, dispatch)
            self.assertIsNotNone(m, f"{name}: no view<512xNxBxKxi8> declaration")
            got = (int(m.group(1)), int(m.group(2)))
            self.assertEqual(
                got, (blocks, size),
                f"{name}: {fmt} over {width} values needs {blocks}x{size} "
                f"(row {blocks * size} B), declares {got[0]}x{got[1]} "
                f"(row {got[0] * got[1]} B)")

    def test_kernel_row_bytes_agree(self):
        down = read(os.path.join("kernel", "expert_down.loom"))
        values, size = BLOCKS["iq4_nl"]
        m = re.search(r"%q4nl_row_bytes = index\.constant (\d+) : offset", down)
        self.assertIsNotNone(m, "expert_down.loom has no %q4nl_row_bytes")
        self.assertEqual(int(m.group(1)), (640 // values) * size)

        m = re.search(r"%q4nl_bytes = index\.constant (\d+) : offset", down)
        self.assertIsNotNone(m, "expert_down.loom has no %q4nl_bytes block stride")
        self.assertEqual(int(m.group(1)), size)

    def test_shared_views_match_block_layout(self):
        dispatch = read(os.path.join("dispatch", "experts.loom"))
        for name, rows, width, fmt in SHARED_ROWS:
            values, size = BLOCKS[fmt]
            blocks = width // values
            pat = r'\.' + name + r'\.weight"\[%layer\] : view<(\d+)x(\d+)x(\d+)xi8>'
            m = re.search(pat, dispatch)
            self.assertIsNotNone(m, f"{name}: no view<NxBxKxi8> declaration")
            got_rows, got = int(m.group(1)), (int(m.group(2)), int(m.group(3)))
            self.assertEqual(
                got_rows, rows,
                f"{name}: declares {got_rows} rows, expected {rows}")
            self.assertEqual(
                got, (blocks, size),
                f"{name}: {fmt} over {width} values needs {blocks}x{size} "
                f"(row {blocks * size} B), declares {got[0]}x{got[1]} "
                f"(row {got[0] * got[1]} B)")


class Q6kFastPath(unittest.TestCase):
    """The sub-64-token path reads Q6_K gate/up, not the Q8_0 it once assumed.

    A Q6_K superblock is 210 B and splits 32 decoded values across two
    half-scales, so a decoder that assumes 34-byte Q8_0 blocks or one scale per
    group compiles and links cleanly while returning garbage for short prompts.
    """

    def test_gate_up_uses_q6k_partial(self):
        src = read(os.path.join("kernel", "experts.loom"))
        body = src[src.index("@shared_gate_up"):]
        self.assertNotIn(
            "@flash_next_q8_partial", body,
            "@shared_gate_up still calls the Q8_0 partial on a Q6_K tensor")
        self.assertIn(
            "@flash_next_q6k_partial", body,
            "@shared_gate_up does not call @flash_next_q6k_partial")

    def test_q6k_stride_and_half_scales(self):
        src = read(os.path.join("kernel", "q6k.loom"))
        m = re.search(r"%superblock_bytes = index\.constant (\d+) : offset", src)
        self.assertIsNotNone(m, "q6k.loom has no superblock stride")
        self.assertEqual(int(m.group(1)), BLOCKS["q6_k"][1],
                         "Q6_K stride disagrees with the block layout")

        self.assertIn("%lower = vector.slice %codes[0]", src,
                      "codes are not split into two half-scale domains")
        self.assertIn("%upper = vector.slice %codes[16]", src)
        for half in ("%dot_lo, %s0", "%dot_hi, %s1"):
            self.assertIn(half, src,
                          "each 16-value half must apply its own half-scale")

    def test_no_uniform_scale_in_q6k(self):
        src = read(os.path.join("kernel", "q6k.loom"))
        self.assertNotIn(
            "scalar.mulf %s0, %s1", src,
            "s0 and s1 are two different half-scales, not a factor pair")

    def test_group_assembly_matches_ggml(self):
        """Eight packets must land on values 4p..4p+3, halves on their own scale.

        IR proves the constants exist, not that the order is right. Rebuild a
        group from the library's packet accessors and require it to equal a
        literal transcription of ggml's dequantize_row_q6_K, then prove the
        comparison has teeth by reversing the packet order.
        """
        import random
        import struct

        def f16(b, o):
            return struct.unpack("<e", b[o:o + 2])[0]

        def word(b, o):
            return struct.unpack("<I", b[o:o + 4])[0]

        def reference(blk):
            d = f16(blk, 208)
            sc = struct.unpack("<16b", blk[192:208])
            ql, qh = blk[0:128], blk[128:192]
            y = [0.0] * 256
            for n in range(2):
                s = n * 8
                for l in range(32):
                    i = l // 16
                    q1 = ((ql[n * 64 + l] & 0x0F) | (((qh[n * 32 + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql[n * 64 + l + 32] & 0x0F) | (((qh[n * 32 + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)) - 32
                    y[n * 128 + l + 0] = d * sc[s + i + 0] * q1
                    y[n * 128 + l + 32] = d * sc[s + i + 2] * q2
                    y[n * 128 + l + 64] = d * sc[s + i + 4] * q3
                    y[n * 128 + l + 96] = d * sc[s + i + 6] * q4
            return y

        def codes4(blk, group, packet):
            within = group % 4
            half = group // 4
            low = half * 16 + (within % 2) * 8 + packet
            high = half * 8 + packet
            lw = word(blk, low * 4)
            hw = word(blk, 128 + high * 4)
            lo = (lw >> ((within // 2) * 4)) & 0x0F0F0F0F
            hi = ((hw >> (within * 2)) & 0x03030303) << 4
            return [float(c) - 32.0 for c in struct.unpack("<4B", struct.pack("<I", lo | hi))]

        def assemble(blk, group, reverse=False):
            pkts = range(8)
            if reverse:
                pkts = reversed(pkts)
            vals = []
            for p in pkts:
                vals.extend(codes4(blk, group, p))
            s0, s1 = struct.unpack("<2b", blk[192 + group * 2:194 + group * 2])
            d = f16(blk, 208)
            return ([v * s0 * d for v in vals[:16]]
                    + [v * s1 * d for v in vals[16:]])

        random.seed(20261202)
        rev_matches = 0
        for _ in range(8):
            blk = bytes(random.getrandbits(8) for _ in range(210))
            blk = blk[:208] + struct.pack("<e", random.uniform(0.001, 0.05))
            ref = reference(blk)
            for group in range(8):
                got = assemble(blk, group)
                for a, w in zip(got, ref[group * 32:(group + 1) * 32]):
                    self.assertAlmostEqual(a, w, places=12)
                rev = assemble(blk, group, reverse=True)
                if all(abs(a - w) <= 1e-9 for a, w in
                       zip(rev, ref[group * 32:(group + 1) * 32])):
                    rev_matches += 1
        self.assertEqual(rev_matches, 0,
                         "reversed packet order still matched; the check is blind")


if __name__ == "__main__":
    unittest.main()
