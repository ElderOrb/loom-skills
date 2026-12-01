"""run_kernel_tests.sh: a device fault in one case (loom-test ends without its report) fails that case by name and keeps
every other case's result; a compile error still fails the whole file once.

Found on the Ornith-1.0-9B SDK 0.3.0 uplift (loom-skills#1715): a GPU fault (DATA_LOSS, then a segfault) while
flash_batch_invariant_s5 ran lost the report of all 85 cases, which the qualification read as ~80 missing kernel tests."""
import json, os, subprocess, sys, tempfile, unittest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "skills", "loom-port-llm", "starter", "run_kernel_tests.sh")

# A stand-in for loom-test: the whole file (no --case) crashes when CRASH names any case of it; --case=@X reports X,
# failing (crash, no report) when X is CRASH_ALONE, or every run when COMPILE_ERROR is set.
FAKE = r'''#!/usr/bin/env python3
import json, os, re, sys
src = open(sys.argv[1]).read()
names = re.findall(r"^check\.case public @(\w+)", src, re.M)
if os.environ.get("COMPILE_ERROR"):
    print("SYMBOL error: @g_missing", file=sys.stderr); sys.exit(1)
case = next((a.split("@", 1)[1] for a in sys.argv if a.startswith("--case=@")), None)
crash = os.environ.get("CRASH", "")
if case is None and crash in names or case is not None and case == os.environ.get("CRASH_ALONE"):
    print("IREE HAL device event: driver_failure status=DATA_LOSS(15)", file=sys.stderr); sys.exit(139)
run = [case] if case else names
print(json.dumps({"format": "loom.test.v0", "samples": [{"case": n, "passed": True, "expectations": {}} for n in run]}))
'''


def _run(env):
    with tempfile.TemporaryDirectory() as w:
        bindir = os.path.join(w, "venv", "bin"); os.makedirs(bindir)
        os.symlink(sys.executable, os.path.join(bindir, "python"))
        fake = os.path.join(bindir, "loom-test"); open(fake, "w").write(FAKE); os.chmod(fake, 0o755)
        prog = os.path.join(w, "pkg", "program"); os.makedirs(prog)
        open(os.path.join(prog, "llm.loom"), "w").write("// no kernels\n")
        tests = os.path.join(w, "t"); os.makedirs(tests)
        open(os.path.join(tests, "cases.loom-test"), "w").write(
            "".join(f"check.case public @{n} {{\n  check.return\n}}\n" for n in ("a", "b", "c")))
        r = subprocess.run(["bash", SCRIPT, os.path.join(w, "pkg"), tests], capture_output=True, text=True,
                           env={**os.environ, "VENV": os.path.join(w, "venv"), "DEVICE_ARCH": "gfx1151", **env})
        return r.returncode, r.stdout


@unittest.skipIf(os.name == "nt", "run_kernel_tests.sh is a bash script")
class RunKernelTests(unittest.TestCase):
    def test_all_pass(self):
        rc, out = _run({})
        self.assertEqual(rc, 0, out)
        self.assertIn("3/3 passed", out)

    def test_transient_fault_reruns_each_case(self):
        rc, out = _run({"CRASH": "b"})
        self.assertEqual(rc, 0, out)
        self.assertIn("ran one at a time", out)
        self.assertIn("3/3 passed", out)

    def test_fault_fails_only_its_case(self):
        rc, out = _run({"CRASH": "b", "CRASH_ALONE": "b"})
        self.assertEqual(rc, 1, out)
        self.assertIn("PASS a", out); self.assertIn("PASS c", out)
        self.assertRegex(out, r"(?m)^FAIL b loom-test stopped without a report: .*DATA_LOSS")
        self.assertIn("2/3 passed", out)
        self.assertNotIn("FAIL compile", out)

    def test_compile_error_fails_the_file(self):
        rc, out = _run({"COMPILE_ERROR": "1"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL compile: loom-test produced no results (out.json)", out)
        self.assertIn("SYMBOL error", out)


if __name__ == "__main__":
    unittest.main()
