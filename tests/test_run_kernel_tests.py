"""run_kernel_tests.sh: a device fault in one case (loom-test ends without its report) fails that case by name and keeps
every other case's result; a case without a result of its own always fails (a negative control too); a compile error
still fails the whole file once.

Found on the Ornith-1.0-9B SDK 0.3.0 uplift (loom-skills#1715): a GPU fault (DATA_LOSS, then a segfault) while
flash_batch_invariant_s5 ran lost the report of all 85 cases, which the qualification read as ~80 missing kernel tests."""
import os, subprocess, sys, tempfile, unittest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "skills", "loom-port-llm", "starter", "run_kernel_tests.sh")

# A stand-in for loom-test. The whole file (no --case) crashes when CRASH names one of its cases; --case=@X crashes when
# X is CRASH_ALONE and hangs when X is HANG_ALONE; COMPILE_ERROR fails every run with a SYMBOL error; EMPTY writes a
# report without samples; DROP leaves that case out of the whole-file report. A *_negcontrol case fails, as it must.
FAKE = r'''#!/usr/bin/env python3
import json, os, re, sys, time
src = open(sys.argv[1]).read()
names = re.findall(r"^check\.case public @(\w+)", src, re.M)
if os.environ.get("COMPILE_ERROR"):
    print("SYMBOL error: @g_missing", file=sys.stderr); sys.exit(1)
case = next((a.split("@", 1)[1] for a in sys.argv if a.startswith("--case=@")), None)
if case is None and os.environ.get("CRASH", "") in names or case is not None and case == os.environ.get("CRASH_ALONE"):
    print("IREE HAL device event: driver_failure status=DATA_LOSS(15)", file=sys.stderr); sys.exit(139)
if case is not None and case == os.environ.get("HANG_ALONE"):
    time.sleep(60)
run = [] if os.environ.get("EMPTY") else [case] if case else [n for n in names if n != os.environ.get("DROP")]
print(json.dumps({"format": "loom.test.v0", "samples": [
    {"case": n, "passed": not n.endswith("_negcontrol"), "expectations": {}} for n in run]}))
'''


def _run(env, cases=("a", "b", "c")):
    with tempfile.TemporaryDirectory() as w:
        bindir = os.path.join(w, "venv", "bin"); os.makedirs(bindir)
        os.symlink(sys.executable, os.path.join(bindir, "python"))
        fake = os.path.join(bindir, "loom-test"); open(fake, "w").write(FAKE); os.chmod(fake, 0o755)
        prog = os.path.join(w, "pkg", "program"); os.makedirs(prog)
        open(os.path.join(prog, "llm.loom"), "w").write("// no kernels\n")
        tests = os.path.join(w, "t"); os.makedirs(tests)
        open(os.path.join(tests, "cases.loom-test"), "w").write(
            "".join(f"check.case public @{n} {{\n  check.return\n}}\n" for n in cases))
        r = subprocess.run(["bash", SCRIPT, os.path.join(w, "pkg"), tests], capture_output=True, text=True,
                           env={**os.environ, "VENV": os.path.join(w, "venv"), "DEVICE_ARCH": "gfx1151", **env})
        return r.returncode, r.stdout


@unittest.skipIf(os.name == "nt", "run_kernel_tests.sh is a bash script")
class RunKernelTests(unittest.TestCase):
    def test_all_pass(self):
        rc, out = _run({})
        self.assertEqual(rc, 0, out)
        self.assertIn("3/3 passed", out)
        self.assertNotIn("one at a time", out)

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

    def test_negative_control_that_crashes_fails(self):
        rc, out = _run({"CRASH": "x_negcontrol", "CRASH_ALONE": "x_negcontrol"}, cases=("a", "x_negcontrol"))
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^FAIL x_negcontrol .*stopped without a report")
        self.assertIn("1/2 passed", out)

    def test_negative_control_that_fails_passes(self):
        rc, out = _run({}, cases=("a", "x_negcontrol"))
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS x_negcontrol (negative control failed, as it must)", out)

    def test_hanging_case_times_out(self):
        rc, out = _run({"CRASH": "b", "HANG_ALONE": "b", "KTEST_CASE_TIMEOUT": "2"})
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^FAIL b .*timed out after 2 s")
        self.assertIn("2/3 passed", out)

    def test_empty_report_fails_every_case(self):
        rc, out = _run({"EMPTY": "1"})
        self.assertEqual(rc, 1, out)
        for c in "abc":
            self.assertRegex(out, rf"(?m)^FAIL {c} no result for this case in out\.json")
        self.assertIn("0/3 passed", out)

    def test_case_missing_from_report_fails(self):
        rc, out = _run({"DROP": "c"})
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^FAIL c no result")
        self.assertIn("2/3 passed", out)

    def test_compile_error_fails_the_file_without_reruns(self):
        rc, out = _run({"COMPILE_ERROR": "1"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL compile: loom-test produced no results (out.json)", out)
        self.assertIn("SYMBOL error", out)
        self.assertNotIn("one at a time", out)


if __name__ == "__main__":
    unittest.main()
