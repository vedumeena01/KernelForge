"""TEST ONLY. Runs the notebook's own cells; no hosted runtime is involved.

The end-to-end case needs CMake, a C++ compiler and a POSIX system. It builds a
small launcher around the stub, so it proves the workflow and no kernel.
"""
import ast
import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NOTEBOOK = ROOT / "notebooks" / "KernelForge_GPU_Lab.ipynb"
CELLS = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]

CMAKE = """cmake_minimum_required(VERSION 3.20)
project(TestOnlyFixture CXX)
option(KF_ENABLE_CUDA "" OFF)
if(KF_ENABLE_CUDA)
  message(FATAL_ERROR "TEST ONLY fixture has no CUDA")
endif()
enable_testing()
add_executable(kf_bench launcher.cpp)
target_compile_definitions(kf_bench PRIVATE PY="@PY@" STUB="${CMAKE_SOURCE_DIR}/qa/tests/stub_kf_bench.py")
set_target_properties(kf_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME help COMMAND kf_bench --help)
"""
EMULATED_CMAKE = """cmake_minimum_required(VERSION 3.20)
# TEST ONLY: the real sources, with the CPU emulator in place of CUDA.
project(TestOnlyEmulated CXX)
option(KF_ENABLE_CUDA "" OFF)
set(CMAKE_CXX_STANDARD 17)
enable_testing()
add_executable(kf_bench src/main.cpp)
target_compile_definitions(kf_bench PRIVATE KF_TEST_ONLY)
if(KF_ENABLE_CUDA)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/emulator/translate.py
    ${CMAKE_SOURCE_DIR}/src/gpu.cu ${CMAKE_BINARY_DIR}/gpu.cpp COMMAND_ERROR_IS_FATAL ANY)
  target_sources(kf_bench PRIVATE ${CMAKE_BINARY_DIR}/gpu.cpp)
  target_compile_definitions(kf_bench PRIVATE KF_GPU)
  target_include_directories(kf_bench PRIVATE tests/emulator src)
endif()
set_target_properties(kf_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME help COMMAND kf_bench --help)
"""
LAUNCHER = """// TEST ONLY: forwards to the Python stub. Not a benchmark.
#include <unistd.h>
#include <vector>
int main(int argc, char** argv) {
  std::vector<char*> a{const_cast<char*>(PY), const_cast<char*>(STUB)};
  for (int i = 1; i < argc; ++i) a.push_back(argv[i]);
  a.push_back(nullptr);
  execv(PY, a.data());
  return 1;
}
"""


def fixture_zip(path, accept_fixtures):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("CMakeLists.txt", CMAKE.replace("@PY@", sys.executable))
        z.writestr("launcher.cpp", LAUNCHER)
        for name in ("qa/check.py", "qa/verify_results.py", "qa/tests/stub_kf_bench.py", "scripts/make_report.py",
                     "profiling/kf_profile.py"):
            text = (ROOT / name).read_text(encoding="utf-8")
            if accept_fixtures:
                text = text.replace("ALLOW_FIXTURE_DEFAULT = False", "ALLOW_FIXTURE_DEFAULT = True")
            z.writestr(name, text)


class Notebook(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.output = io.StringIO()

    def execute(self, cells, **options):
        ns = {"__name__": "__main__"}
        with contextlib.redirect_stdout(self.output):
            exec(compile(CELLS[0], "cell-0", "exec"), ns)
            ns.update(WORK_ROOT=str(self.tmp), **options)
            for i in range(1, cells):
                exec(compile(CELLS[i], f"cell-{i}", "exec"), ns)
        return ns

    def bundle(self, name):
        with zipfile.ZipFile(self.tmp / name) as z:
            self.assertIsNone(z.testzip())
            return z.namelist(), json.loads(z.read("status.json"))

    def test_structure_and_syntax(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual((nb["nbformat"], nb["nbformat_minor"]), (4, 5))
        ids = [c["id"] for c in nb["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for c in nb["cells"]:
            self.assertIn(c["cell_type"], ("code", "markdown"))
            self.assertTrue(all(isinstance(s, str) for s in c["source"]))
            if c["cell_type"] == "code":
                self.assertEqual((c["outputs"], c["execution_count"]), ([], None))
                ast.parse("".join(c["source"]), feature_version=(3, 10))

    def test_generated_file_is_current(self):
        proc = subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--check"], capture_output=True)
        self.assertEqual(proc.returncode, 0)

    def test_archive_validation(self):
        ns = self.execute(2)
        exec(compile(CELLS[2].split("with stage(")[0], "cell-2", "exec"), ns)

        def attempt(entries, n=[0]):
            n[0] += 1
            path = self.tmp / f"a{n[0]}.zip"
            with warnings.catch_warnings(), zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
                warnings.simplefilter("ignore")
                for name, data, mode in entries:
                    info = zipfile.ZipInfo(name)
                    info.filename = name  # keep backslashes on Windows
                    info.external_attr = mode << 16
                    z.writestr(info, data)
            ns["safe_extract"](path, self.tmp / f"x{n[0]}")
            return self.tmp / f"x{n[0]}"

        root = ("CMakeLists.txt", "x", stat.S_IFREG | 0o644)
        folder = attempt([root, ("src/", "", stat.S_IFDIR | 0o755), ("src/a.cu", "hello", 0)])
        self.assertEqual((folder / "src/a.cu").read_text(), "hello")
        for bad in ("../evil", "/etc/passwd", "a/../../b", "C:/x", "a\\b", "a//b", "a/./b", "nul", "aux.txt", "a.",
                    "caf\u00e9", "x" * 300):
            with self.subTest(bad[:20]), self.assertRaisesRegex(ValueError, "unsafe"):
                attempt([root, (bad, "x", 0)])
        for entries, pattern in (([root, root], "duplicate"), ([root, ("A", "", 0), ("a", "", 0)], "duplicate"),
                                 ([root, ("l", "/etc/passwd", stat.S_IFLNK | 0o777)], "link or special"),
                                 ([root, ("p", "", stat.S_IFIFO)], "link or special"),
                                 ([root, ("a", "", 0), ("a/b", "", 0)], "both a file"),
                                 ([("KernelForge/CMakeLists.txt", "x", 0)], "not at the archive root")):
            with self.subTest(pattern), self.assertRaisesRegex(ValueError, pattern):
                attempt(entries)
        ns["MAX_BYTES"] = 1000
        with self.assertRaisesRegex(ValueError, "too much data"):
            attempt([root, ("big", "0" * 5000, 0)])
        ns["MAX_FILES"] = 1
        with self.assertRaisesRegex(ValueError, "too many"):
            attempt([root, ("b", "", 0)])
        with self.assertRaises(FileExistsError):
            ns["safe_extract"](self.tmp / "a1.zip", folder)

    def test_missing_source_leaves_a_diagnostic_bundle(self):
        with self.assertRaises(FileNotFoundError):
            self.execute(3)
        _, status = self.bundle("KernelForge_DIAGNOSTIC_FAILED.zip")
        self.assertEqual((status["status"], status["stages"]), ("FAILED", {"unpack": "failed"}))
        self.assertFalse((self.tmp / "KernelForge_Results.zip").exists())

    def test_explicit_cuda_without_toolchain_fails(self):
        if shutil.which("nvcc"):
            self.skipTest("nvcc is present")
        fixture_zip(self.tmp / "KernelForge_Source.zip", True)
        with self.assertRaises((RuntimeError, OSError)):
            self.execute(4, BACKEND="cuda")
        self.assertEqual(self.bundle("KernelForge_DIAGNOSTIC_FAILED.zip")[1]["stages"]["detect"], "failed")

    def test_stage_order_and_steps(self):
        ns = self.execute(2)
        with self.assertRaisesRegex(RuntimeError, "Run the earlier cells"):
            with ns["stage"]("later", "earlier"):
                pass
        with contextlib.redirect_stdout(self.output):
            with self.assertRaisesRegex(RuntimeError, "ended with 7"):
                ns["run_step"]("seven", [sys.executable, "-c", "raise SystemExit(7)"])
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                ns["run_step"]("slow", [sys.executable, "-c", "import time; time.sleep(60)"], timeout=1)
        self.assertNotIn(str(Path.home()), json.dumps(ns["STATE"]))

    @unittest.skipIf(os.name == "nt" or not (shutil.which("cmake") and shutil.which("c++")),
                     "needs POSIX, CMake and a C++ compiler")
    def test_whole_notebook_on_the_test_only_project(self):
        fixture_zip(self.tmp / "KernelForge_Source.zip", True)
        self.execute(len(CELLS), ITERATIONS=5)
        names, status = self.bundle("KernelForge_Results.zip")
        self.assertEqual(status["status"], "completed for: cpu")
        self.assertTrue(any("CUDA was not executed" in n for n in status["notes"]))
        for name in ("report/report.md", "results/full-cpu/samples.json", "check-cpu.json", "software.json"):
            self.assertIn(name, names)
        with zipfile.ZipFile(self.tmp / "KernelForge_Results.zip") as z:
            self.assertIn("TEST ONLY", z.read("report/report.md").decode())
            self.assertFalse(any(str(self.tmp).encode() in z.read(n) for n in names))

    def unpack_only(self, kaggle, **options):
        ns = self.execute(2)
        with contextlib.redirect_stdout(self.output):
            exec(compile(CELLS[2].replace("/kaggle/input", kaggle.as_posix()), "cell-2", "exec"), {**ns, **options})
        return self.output.getvalue()

    def test_source_names_and_unpacked_dataset(self):
        data = self.tmp / "input"
        fixture_zip(self.tmp / "KernelForge_Source.zip", True)
        self.assertIn("Extracted 7 files", self.unpack_only(data))
        with zipfile.ZipFile(self.tmp / "KernelForge_Final.zip", "w") as z:
            z.writestr("CMakeLists.txt", "x")
        self.assertIn("Extracted 1 files", self.unpack_only(data))     # the new name wins
        for p in self.tmp.glob("KernelForge_*.zip"):
            p.unlink()
        folder = data / "my-dataset" / "KernelForge_Final"             # what Kaggle leaves
        (folder / "src").mkdir(parents=True)
        (folder / "CMakeLists.txt").write_text("x")
        (folder / "src" / "gpu.cu").write_text("y")
        self.assertIn("Extracted 2 files", self.unpack_only(data))
        self.assertIn("unpacked dataset", self.output.getvalue())

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cmake") and shutil.which("c++"),
                         "needs Linux, CMake and a C++ compiler")
    def test_cuda_branch_on_the_emulator(self):
        """Every CUDA cell runs, with nvcc off PATH, on the real kernels in the CPU emulator."""
        with zipfile.ZipFile(self.tmp / "KernelForge_Final.zip", "w") as z:
            z.writestr("CMakeLists.txt", EMULATED_CMAKE)
            for name in ("qa/check.py", "qa/verify_results.py", "scripts/make_report.py", "profiling/kf_profile.py",
                         "src/main.cpp", "src/core.hpp", "src/gpu.cu", "tests/emulator/cuda_runtime.h", "tests/emulator/translate.py"):
                text = (ROOT / name).read_text(encoding="utf-8")
                z.writestr(name, text.replace("ALLOW_FIXTURE_DEFAULT = False", "ALLOW_FIXTURE_DEFAULT = True"))
        tools = self.tmp / "toolkit" / "bin"
        tools.mkdir(parents=True)
        for name, body in (("nvcc", 'echo "TEST ONLY nvcc 1.0"'),
                           ("nvidia-smi", 'case "$1" in *compute_cap*) echo 7.5;; *) echo "TEST ONLY GPU, 1.0, 1 MiB";; esac')):
            (tools / name).write_text("#!/bin/sh\n" + body + "\n")
            (tools / name).chmod(0o755)
        with mock.patch.dict(os.environ, {"CUDA_HOME": str(tools.parent)}):
            self.assertIsNone(shutil.which("nvcc"))
            self.execute(len(CELLS), ITERATIONS=5, RUN_FULL=False)
        names, status = self.bundle("KernelForge_Results.zip")
        self.assertEqual(status["status"], "completed for: cpu, cuda")
        configure = next(s["command"] for s in status["steps"] if s["name"] == "configure-cuda")
        self.assertIn("-DCMAKE_CUDA_COMPILER=<work>/toolkit/bin/nvcc", configure)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", configure)
        self.assertIn("results/smoke-cuda-reverse/samples.json", names)
        with zipfile.ZipFile(self.tmp / "KernelForge_Results.zip") as z:
            check = json.loads(z.read("check-cuda.json"))
            report = z.read("report/report.md").decode()
        self.assertEqual((check["verdict"], len(check["coverage"])), ("PASS", 13))
        self.assertIn("## Order check: TEST ONLY EMULATOR", report)
        self.assertIn("TEST ONLY", report.splitlines()[2])

    @unittest.skipIf(os.name == "nt" or not (shutil.which("cmake") and shutil.which("c++")),
                     "needs POSIX, CMake and a C++ compiler")
    def test_real_mode_stops_on_the_stub(self):
        fixture_zip(self.tmp / "KernelForge_Source.zip", False)
        with self.assertRaisesRegex(RuntimeError, "verify-smoke-cpu"):
            self.execute(len(CELLS), ITERATIONS=5)
        self.assertEqual(self.bundle("KernelForge_DIAGNOSTIC_FAILED.zip")[1]["stages"]["verify"], "failed")
        self.assertFalse((self.tmp / "KernelForge_Results.zip").exists())


if __name__ == "__main__":
    unittest.main()
