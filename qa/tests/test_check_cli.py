"""TEST ONLY. Judges qa/check.py by exit status while it drives the stub."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check  # noqa: E402


CPU = ("--backend", "cpu", "--jobs", "4")
QUICK = ("--skip-negative",)
# name: (arguments, injected fault, whether the stub claims to have a GPU)
SCENARIOS = {
    "full": (CPU, "", True),
    "real_mode": ((*CPU, "--op", "reduce", *QUICK, "--reject-fixtures"), "", True),
    "no_gpu": (("--backend", "cuda"), "", False),
    "partial": (("--backend", "cuda", "--op", "reduce", *QUICK), "one_variant_unavailable", True),
    "wrong_stride": ((*CPU, "--op", "matmul", *QUICK), "wrong_stride", True),
    "swapped_axes": ((*CPU, "--op", "transpose", *QUICK), "swapped_axes", True),
    "omit_last": ((*CPU, "--op", "reduce", *QUICK), "omit_last", True),
    "accept_zero": ((*CPU, "--op", "reduce"), "accept_zero", False),
    "silent_fallback": ((*CPU, "--op", "reduce"), "silent_fallback", False),
    "overwrite": ((*CPU, "--op", "reduce"), "overwrite", False),
    "ignore_seed": ((*CPU, "--op", "reduce"), "ignore_seed", False),
}


class Processes(unittest.TestCase):
    """Independent scenarios start together, because each one spawns many processes."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.report = Path(tmp.name) / "report.json"

        def run(name):
            args, fault, gpu = SCENARIOS[name]
            extra = ["--json-report", str(cls.report)] if name == "full" else []
            env = {**os.environ, "KF_STUB_FAULT": fault, "KF_STUB_HAS": "gpu" if gpu else ""}
            proc = subprocess.run([sys.executable, str(HERE / "run_check_on_stub.py"), *args, *extra],
                                  capture_output=True, text=True, env=env, timeout=300)
            return proc.returncode, proc.stdout + proc.stderr

        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            cls.done = dict(zip(SCENARIOS, pool.map(run, SCENARIOS)))

    def test_absent_executable(self):
        proc = subprocess.run([sys.executable, str(HERE.parent / "check.py"), "--exe", "no/such/kf_bench",
                               "--backend", "cpu"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("nothing was verified", proc.stderr)

    def test_full_pass_and_report(self):
        code, text = self.done["full"]
        self.assertEqual(code, 0, text[-2000:])
        self.assertIn("TEST ONLY", text)
        data = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertTrue(data["fixture"])
        self.assertEqual(data["failed"], 0)

    def test_stub_can_never_pass_real_mode(self):
        code, text = self.done["real_mode"]
        self.assertEqual(code, 1)
        self.assertIn("TEST ONLY fixture", text)

    def test_unavailable_gpu_is_not_a_pass(self):
        code, text = self.done["no_gpu"]
        self.assertEqual(code, 3)
        self.assertIn("UNAVAILABLE", text)
        self.assertIn(" 0 passed", text)

    def test_partial_coverage(self):
        code, text = self.done["partial"]
        self.assertEqual(code, 4)
        self.assertRegex(text, r"reduce/warp\s+0 / 17")

    def test_injected_defects(self):
        for name, pattern in (("wrong_stride", "wrong elements"), ("swapped_axes", "axes not swapped"),
                              ("omit_last", "omitting the last"), ("accept_zero", "expected 2"),
                              ("silent_fallback", "requested 'cuda'"), ("overwrite", "expected 1 or 2"),
                              ("ignore_seed", "identical inputs")):
            with self.subTest(name):
                code, text = self.done[name]
                self.assertEqual(code, 1)
                self.assertRegex(text, pattern)
                self.assertIn("reproduce:", text)

    def test_crash_and_timeout(self):
        env = dict(os.environ)
        for fault, pattern, limit in (("crash", "exit|signal", 30), ("hang", "timed out", 1)):
            with self.subTest(fault):
                os.environ["KF_STUB_FAULT"] = fault
                try:
                    session = check.Session([sys.executable, str(HERE / "stub_kf_bench.py")], "cpu",
                                            timeout=limit, allow_fixture=True, log=lambda *_: None)
                    session.positive("reduce", "reference", "33")
                    session.close()
                finally:
                    os.environ.clear()
                    os.environ.update(env)
                self.assertEqual(session.results[0]["status"], "failed")
                self.assertRegex(session.results[0]["detail"], pattern)


if __name__ == "__main__":
    unittest.main()
