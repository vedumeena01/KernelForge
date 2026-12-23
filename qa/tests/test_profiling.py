"""TEST ONLY. Checks command generation and outcome handling without CUDA."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "profiling"))
sys.path.insert(0, str(ROOT / "qa"))
import kf_profile as kp  # noqa: E402
import verify_results as vr  # noqa: E402

NAMES = {"memcheck": 9, "racecheck": 9, "synccheck": 9, "initcheck": 9, "ncu": 9, "nsys": 9}
# Imitates the profilers' interface only. It inspects nothing.
FAKE = r'''
import os, pathlib, sys
a, mode = sys.argv[1:], os.environ.get("KF_FAKE", "")
if a[0] == "--list-sections": print("Occupancy  Occupancy\nLaunchStats  Launch Statistics"); sys.exit()
if a[0] == "--query-metrics": print("dram__bytes_read  # of bytes\nother__metric x"); sys.exit()
if a[0] == "stats": print("stats"); sys.exit()
if mode == "hang":
    import time; time.sleep(60)
if "--out" in a: pathlib.Path(a[a.index("--out") + 1]).mkdir()
for flag, ext in (("--export", ".ncu-rep"), ("--output", ".nsys-rep")):
    if flag in a and mode != "noreport": pathlib.Path(a[a.index(flag) + 1] + ext).write_text("TEST ONLY")
if mode == "denied": print("ERR_NVGPUCTRPERM"); sys.exit(1)
if "--tool" in a:
    errors = 2 if mode == "errors" else 0
    if a[a.index("--tool") + 1] == "racecheck":
        print(f"RACECHECK SUMMARY: {errors} hazards displayed ({errors} errors, 0 warnings)")
    else: print(f"ERROR SUMMARY: {errors} errors")
    sys.exit(99 if errors else 0)
'''


class Commands(unittest.TestCase):
    def test_dry_run_covers_every_variant_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(ROOT / "profiling/kf_profile.py"), "run", "--exe", "none/kf_bench",
                                   "--out", str(Path(tmp) / "p"), "--dry-run"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        lines = proc.stdout.splitlines()
        self.assertIn("nothing is executed", lines[0])
        for tool, count in NAMES.items():
            self.assertEqual(sum(f"-{tool}-" in x and "nsys stats" not in x and " stats " not in x for x in lines), count, tool)
        for op, variants in kp.VARIANTS.items():
            for v in variants:
                self.assertIn(f"--op {op} --suite smoke --variant {v} ", proc.stdout)

    def test_sanitizer_commands(self):
        for kind, flags in (("memcheck", ["--leak-check", "full"]), ("racecheck", ["--racecheck-report", "all"]),
                            ("synccheck", []), ("initcheck", ["--track-unused-memory"])):
            self.assertEqual(kp.sanitizer_command("cs", kind, ["app", "x"]),
                             ["cs", "--tool", kind, "--error-exitcode", "99", *flags, "app", "x"])

    def test_ncu_requests_only_supported_names(self):
        argv = kp.ncu_command("ncu", "r", ["app"], {"Occupancy"}, {"dram__bytes_read"})
        self.assertEqual(argv.count("--section"), 1)
        self.assertEqual(argv[argv.index("--metrics") + 1], "dram__bytes_read")
        self.assertNotIn("--metrics", kp.ncu_command("ncu", "r", ["app"], None, None))
        self.assertEqual(kp.parse_metric_names("  dram__bytes_read   text\nDevice x__y"), {"dram__bytes_read"})

    def test_bad_usage(self):
        for args in (["--variant", "x"], ["--shape", "3"], ["--op", "matmul", "--shape", "3x4"], ["--tools", "gdb"],
                     ["--op", "vector", "--variant", "a;b"], ["--op", "vector", "--shape", "0"], ["--timeout", "0"], []):
            with self.subTest(args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                kp.main(["run", "--exe", "missing", "--out", "unused", *args])
            self.assertEqual(stop.exception.code, 2)

    def test_classify(self):
        clean = "ERROR SUMMARY: 0 errors"
        for kind, code, text, want in (
                ("memcheck", 0, clean, "passed"), ("memcheck", 0, "", "failed"), ("memcheck", 99, "", "findings"),
                ("memcheck", 0, "ERROR SUMMARY: 1 error", "findings"), ("memcheck", 1, clean, "failed"),
                ("memcheck", 0, "LEAK SUMMARY: 1024 bytes leaked in 1 allocations\n" + clean, "findings"),
                ("racecheck", 0, "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)", "passed"),
                ("racecheck", 0, "RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)", "findings"),
                ("racecheck", 0, clean, "failed"), ("synccheck", 3, clean, "unavailable"),
                ("initcheck", None, clean, "timeout"), ("ncu", 1, "==ERROR== ERR_NVGPUCTRPERM", "skipped"),
                ("ncu", 0, "", "passed"), ("nsys", 5, "", "failed"), ("nsys", 3, "", "unavailable")):
            with self.subTest(kind=kind, code=code, text=text[:20]):
                self.assertEqual(kp.classify(kind, code, text)[0], want)

    def test_exit_status(self):
        for statuses, want in ((["passed"], 0), (["passed", "skipped"], 4), (["skipped", "unavailable"], 3),
                               (["passed", "findings"], 1), (["timeout"], 3), (["passed", "timeout"], 4), ([], 3)):
            self.assertEqual(kp.exit_status(statuses), want)

    def test_redaction(self):
        self.assertNotIn(str(Path.home()), kp.redact(f"x {Path.home()}/cuda"))

    def test_discovery_does_not_fail_without_tools(self):
        self.assertIsNone(kp.find_tool("kf-no-such-tool", {"PATH": ""}))
        self.assertEqual(set(kp.discover()), set(kp.TOOLS))


class FakeTools(unittest.TestCase):
    """The run loop, against a labelled imitation of the tools' interface."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "fake.py").write_text(FAKE, encoding="utf-8")
        self.tool = self.tmp / ("fake.cmd" if os.name == "nt" else "fake.sh")
        self.tool.write_text(f'@"{sys.executable}" "%~dp0fake.py" %*\n' if os.name == "nt" else
                             f'#!/bin/sh\nexec "{sys.executable}" "{self.tmp}/fake.py" "$@"\n', encoding="utf-8")
        self.tool.chmod(0o755)
        (self.tmp / "kf_bench").write_text("TEST ONLY")

    def go(self, mode, tools, timeout="60", present=True):
        found = {n: {"available": present, "path": str(self.tool) if present else None, "version": "TEST ONLY"}
                 for n in kp.TOOLS}
        old, kp.discover = kp.discover, lambda: found
        os.environ["KF_FAKE"] = mode
        out = self.tmp / f"out-{mode}-{present}"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                code = kp.main(["run", "--exe", str(self.tmp / "kf_bench"), "--out", str(out), "--op", "vector",
                                "--variant", "fused", "--tools", tools, "--timeout", timeout])
        finally:
            kp.discover = old
            del os.environ["KF_FAKE"]
        data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["exit_code"], code)
        return code, {r["tool"]: r["status"] for r in data["runs"]}, out

    def test_success_marks_every_benchmark_folder(self):
        code, status, out = self.go("", "sanitizer,ncu,nsys")
        self.assertEqual((code, set(status.values())), (0, {"passed"}))
        folders = list(out.glob("*/kf_out"))
        self.assertEqual(len(folders), 6)
        for f in folders:
            self.assertIn("under a profiler", vr.validate(f, True).errors[0])

    def test_failures_and_skips(self):
        self.assertEqual(self.go("errors", "memcheck,racecheck")[:2],
                         (1, {"memcheck": "findings", "racecheck": "findings"}))
        self.assertEqual(self.go("denied", "ncu")[:2], (3, {"ncu": "skipped"}))
        self.assertEqual(self.go("noreport", "nsys")[:2], (1, {"nsys": "failed"}))
        self.assertEqual(self.go("absent", "ncu,memcheck", present=False)[:2],
                         (3, {"ncu": "skipped", "memcheck": "skipped"}))

    def test_timeout_stops_the_run(self):
        self.assertEqual(self.go("hang", "memcheck", timeout="2")[:2], (3, {"memcheck": "timeout"}))


class Launchers(unittest.TestCase):
    def test_native_launcher_forwards_arguments_and_exit_code(self):
        if os.name == "nt":
            base = ["powershell", "-NoProfile", "-File", str(ROOT / "profiling/run_profile.ps1")]
        else:
            base = ["bash", str(ROOT / "profiling/run_profile.sh")]
        if not shutil.which(base[0]):
            self.skipTest(base[0] + " is missing")
        good = subprocess.run([*base, "run", "--exe", "a b/kf_bench", "--out", "x", "--op", "vector", "--dry-run"],
                              capture_output=True, text=True)
        if "running scripts is disabled" in " ".join(good.stderr.split()):
            self.skipTest("the PowerShell execution policy blocks scripts, and tests must not change it")
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("a b/kf_bench", good.stdout)
        self.assertEqual(subprocess.run([*base, "run"], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
