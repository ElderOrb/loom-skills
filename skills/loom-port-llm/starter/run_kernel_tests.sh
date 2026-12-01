#!/bin/bash
# usage: VENV=~/loom/.venv run_kernel_tests.sh PACKAGE TESTDIR   (TESTDIR from make_kernel_tests.py)
pkg=$(cd "$1" && pwd); dir=$2; venv=${VENV:-$HOME/loom/.venv}
bin=$venv/bin; [ -d "$bin" ] || bin=$venv/Scripts   # Windows venvs use Scripts/
cd "$dir" || exit 1
# The device's architecture (DEVICE_ARCH, else rocminfo / amd-smi): on gfx12 the cases launch the K_rdna4 twin of every
# kernel that has one and skip cases of gfx11-only kernels. Keep only cases whose kernels the generator emitted (mixed
# tensor formats or a changed generator can drop a variant a case launches: that was a SYMBOL error for the whole file).
arch=${DEVICE_ARCH:-$( (rocminfo 2>/dev/null | grep -o -m1 'gfx[1-9][0-9a-f]*' | head -1) || true)}
[ -n "$arch" ] || arch=$( (amd-smi static --asic 2>/dev/null | grep -o -m1 'gfx[1-9][0-9a-f]*' | head -1) || true)
echo "device arch: ${arch:-unknown}"
"$bin/python" "$(dirname "$0")/ktest_select.py" "$pkg/program/llm.loom" cases.loom-test cases_used.loom-test "$arch"
# A split library (split_library.py: program/llm_kernels_N.loom): ktest_select.py wrote one case file per library file,
# cases_used.<file>.loom-test; each runs against its own file (kernel files are separate modules: one combined file
# would put their encoding kernels past hrx-loom's 16-bit value ids again).
rm -rf combined.loom combined.*.loom out.json out.*.json err.txt err.*.txt each
# A device fault in one case (a GPU page fault or hang) ends loom-test before it writes its report, which loses every
# other case of the file. Then each case of that file runs alone (each/): the faulting case fails by name and the others
# keep their results. KTEST_LOOM_ARGS: extra loom-test flags (e.g. --sanitizer=access --sanitizer-reporting=report-only).
run_file() {   # run_file MODULE OUT ERR
  "$bin/loom-test" "$1" --device=${DEVICE:-amdgpu} $KTEST_LOOM_ARGS > "$2" 2> "$3"
  grep -v '^{"format' "$3" | head -20
  "$bin/python" -c 'import json, sys; json.load(open(sys.argv[1]))["samples"]' "$2" 2>/dev/null && return
  mkdir -p each
  for c in $(grep -oE '^check\.case public @[A-Za-z0-9_.]+' "$1" | sed 's/.*@//'); do
    "$bin/loom-test" "$1" --device=${DEVICE:-amdgpu} --case=@$c $KTEST_LOOM_ARGS > "each/${2%.json}.$c.json" 2> "each/${2%.json}.$c.err"
  done
}
if ls cases_used.*.loom-test >/dev/null 2>&1; then
  for c in cases_used.*.loom-test; do g=${c#cases_used.}; g=${g%.loom-test}
    cat "$pkg/program/$g.loom" "$c" > "combined.$g.loom"
    run_file "combined.$g.loom" "out.$g.json" "err.$g.txt"
  done
else
  cat "$pkg/program/llm.loom" cases_used.loom-test > combined.loom
  run_file combined.loom out.json err.txt
fi
"$bin/python" - <<'PY'
import glob, json, os, sys
def report(o):
    try:
        return json.load(open(o))["samples"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
def diagnostics(e, o):
    err = [l for l in open(e, errors="replace") if not l.startswith('{"format')] if os.path.exists(e) else []
    return "".join(err[-30:]) or open(o, errors="replace").read()[-3000:]
samples = []
for o in sorted(glob.glob("out.json") + glob.glob("out.*.json")):
    got = report(o)
    if got is not None:
        samples += got
        continue
    e = o.replace("out", "err", 1).replace(".json", ".txt")
    runs = [(f, report(f)) for f in sorted(glob.glob(f"each/{o[:-len('.json')]}.*.json"))]
    if not any(r is not None for _, r in runs):   # no case ran alone either: a compile/link error (PARSE, TYPE, SYMBOL...)
        print(f"FAIL compile: loom-test produced no results ({o}). Diagnostics ({e} / {o}):")
        print(diagnostics(e, o))
        print("(a case launching a kernel the generator no longer emits shows up as a SYMBOL error: regenerate the tests "
              "with make_kernel_tests.py after changing the generator)")
        sys.exit(1)
    print(f"loom-test stopped without a report on {o} (device fault?): its {len(runs)} cases ran one at a time")
    for f, r in runs:
        if r is None:   # this case stopped loom-test on its own
            why = " ".join(l.strip() for l in diagnostics(f[:-len(".json")] + ".err", f).splitlines() if l.strip())
            r = [{"case": f[len(f"each/{o[:-len('.json')]}."):-len(".json")], "passed": False, "expectations": {},
                  "issues": [{"message": "loom-test stopped without a report: " + why}]}]
        samples += r
d = {"samples": samples}
bad = 0
for s in d["samples"]:
    fails = [f.get("detail", f.get("message", "")) if isinstance(f, dict) else str(f) for f in s["expectations"].get("failures", [])]
    issues = [i.get("message", "") for i in s.get("issues", [])]
    neg = "_negcontrol" in s["case"]   # a negative control must FAIL (it feeds the kernel data in the wrong layout)
    ok = (not s["passed"]) if neg else s["passed"]
    bad += not ok
    print(("PASS " if ok else "FAIL ") + s["case"] + (" (negative control failed, as it must)" if neg and ok else " (negative control passed: the test cannot see a layout error)" if neg else ""), *(x[:300] for x in issues + fails[:2]))
print(f"{len(d['samples']) - bad}/{len(d['samples'])} passed")
sys.exit(1 if bad else 0)
PY
