"""The control program's image geometry (gen_chat_vision, run by loom-test's VM: no GPU) vs preprocess.py (llama.cpp's rule):
granite4_vision anyres (canvas, content, unpadded grid, rows) on image sizes around every candidate's aspect ratio."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_chat_vision as GCV, preprocess as PP, vk_common as V

d = os.environ.get("VISION_TEST_DIR", os.path.join(__import__("tempfile").gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
# Granite Vision 5.0 (clip.vision.image_grid_pinpoints): 384-pixel tiles, up to 10 per image
PIN = [384, 384, 768, 384, 1152, 384, 1536, 384, 1920, 384, 2304, 384, 2688, 384, 3072, 384, 3456, 384, 3840, 384, 384, 768, 768, 768,
       1152, 768, 1536, 768, 1920, 768, 384, 1152, 768, 1152, 1152, 1152, 384, 1536, 768, 1536, 384, 1920, 768, 1920, 384, 2304, 384, 2688,
       384, 3072, 384, 3456, 384, 3840]
PIN = list(zip(PIN[::2], PIN[1::2]))
rng = np.random.default_rng(3)
sizes = [(640, 480), (800, 500), (900, 600), (1024, 768), (300, 1200), (1600, 260), (384, 384), (1, 1), (4096, 4096), (4096, 1), (1, 4096),
         (768, 576), (383, 385), (1152, 768), (37, 2000)] + [tuple(int(v) for v in rng.integers(1, 4097, 2)) for _ in range(40)]
for cw, ch in PIN[:12]:   # near each candidate's aspect ratio (the selection's ties)
    sizes += [(cw // 3, ch // 3), (cw // 3 + 1, ch // 3), (cw * 2 // 5, ch * 2 // 5 + 1)]
src = GCV.geometry_anyres(PIN, 384, 12)
names = ["r_w", "r_h", "r_rows", "r_cw", "r_ch", "r_uw", "r_uh"]
lines = []
for i, (w, h) in enumerate(sizes):
    g = PP.anyres_geometry(w, h, PIN, 384, 12)
    want = [g["canvas"][0], g["canvas"][1], g["rows"], g["content"][0], g["content"][1], g["unpad"][0], g["unpad"][1]]
    lines.append(f"check.case public @geo_{i}_{w}x{h} {{\n  %w = check.literal value({w}) : i32\n  %h = check.literal value({h}) : i32\n"
                 f"  {', '.join('%' + n for n in names)} = func.call @vision_geometry(%w, %h) : (i32, i32) -> ({', '.join(['i32'] * 7)})\n"
                 + "".join(f"  %x_{n} = check.literal value({v}) : i32\n  check.expect.equal actual(%{n}) expected(%x_{n}) : i32\n" for n, v in zip(names, want))
                 + "  check.return\n}\n")
open(os.path.join(d, "geometry.loom"), "w").write(src + "\n" + "".join(lines))
import json, subprocess
r = subprocess.run([os.path.join(V.BIN, "loom-test"), "geometry.loom"], cwd=d, capture_output=True, text=True)
try:
    res = json.loads(r.stdout)
except ValueError:
    print("COMPILE FAIL", (r.stderr + r.stdout)[-3000:]); sys.exit(1)
bad = [s for s in res["samples"] if not s["passed"]]
for s in bad[:10]:
    print("FAIL", s["case"], str(s["expectations"].get("failures"))[:300])
print(("PASS" if not bad and len(res["samples"]) == len(sizes) else "FAIL") + f" t_geometry_granite4_vision ({len(res['samples'])}/{len(sizes)} sizes)")
sys.exit(1 if bad else 0)
