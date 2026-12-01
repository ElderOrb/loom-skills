#!/usr/bin/env python3
"""Generate the granite_vision kbench suite: the starter's vision kernel tests (granite4_vision kernels, the shared
norm/GEMM/attention/resize kernels) and the whole granite4_vision encoder on the real projector (loom-fun's own F16
mmproj, converted from ibm-granite/granite-vision-5.0-4b) vs vision/ref_vit.py, as check.case modules for loom-test,
and the encoder case as a benchmark (bench.loom).

usage: gen_tests.py ROOT OUTDIR [VARIANT ...]     (VARIANT: base)
Env: GRANITE_MMPROJ (a local projector instead of the download), GRANITE_SIZE (source image WxH, default 640x480:
an overview + 2 x 2 grid with unpadding and newline rows)."""
import glob, os, shutil, subprocess, sys, urllib.request
ROOT = os.path.abspath(sys.argv[1]); OUT = os.path.abspath(sys.argv[2])
V = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "vision")
URL = "https://huggingface.co/loom-fun/granite-vision-5.0-4b-GGUF/resolve/main/mmproj-granite-vision-5.0-4b-F16.gguf"
env = dict(os.environ, VISION_TEST_DIR=OUT)
for t in ("test_granite", "test_basic", "test_attn"):
    subprocess.run([sys.executable, os.path.join(V, "tests", t + ".py")], env=dict(env, VISION_TEST_EMIT=t), check=True, cwd=os.path.join(V, "tests"))
mm = os.environ.get("GRANITE_MMPROJ")
if not mm:
    cache = os.path.join(os.path.expanduser("~"), ".cache", "devlab-granite-vision"); os.makedirs(cache, exist_ok=True)
    mm = os.path.join(cache, os.path.basename(URL))
    if not os.path.exists(mm):
        print("download", URL, flush=True)
        urllib.request.urlretrieve(URL, mm + ".part"); os.replace(mm + ".part", mm)
w, h = os.environ.get("GRANITE_SIZE", "640x480").split("x")
subprocess.run([sys.executable, os.path.join(V, "test_encoder.py"), "--nowrite", mm, h, w], env=dict(env, VISION_TEST_EMIT="test_encoder"), check=True, cwd=V)
enc = os.path.join(OUT, "encoder")
for f in glob.glob(os.path.join(enc, "*.npy")):
    os.replace(f, os.path.join(OUT, os.path.basename(f)))
text = open(os.path.join(enc, "test_encoder.loom")).read()
open(os.path.join(OUT, "test_encoder.loom"), "w").write(text)
open(os.path.join(OUT, "bench.loom"), "w").write(text + "\ncheck.benchmark<@t_encoder_granite4_vision> @encoder_bm\n")
shutil.rmtree(enc)
print("wrote", sorted(os.path.basename(f) for f in glob.glob(os.path.join(OUT, "*.loom"))))
