"""TEST ONLY. Run the real src/gpu.cu on the CPU emulator and prove the emulator is strict.

  python3 tests/emulator/test_emulator.py -v        (Linux, needs g++ or clang++)

Passing says the kernel LOGIC is right under the model in cuda_runtime.h. It is not a GPU
run: no NVCC code generation, hardware, driver, timing, cache or profiler is involved.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "qa"))
import check  # noqa: E402
import verify_results  # noqa: E402

CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
FLAGS = ["-std=c++17", "-O1", "-DKF_GPU", "-DKF_TEST_ONLY", f"-I{HERE}", f"-I{ROOT / 'src'}"]

# name -> [(old, new)...]. Every one must be noticed.
MUTANTS = {
    "gemm: no barrier before use": [("            __syncthreads();\n            for(int t=0;t<T;++t) acc", "            for(int t=0;t<T;++t) acc")],
    "gemm: no barrier before reload": [("acc+=left[y][t]*right[t][x];\n            __syncthreads();", "acc+=left[y][t]*right[t][x];")],
    "gemm: wrong A stride": [("a[i*k+base+x]", "a[i*n+base+x]")],
    "gemm: wrong B stride": [("b[(base+y)*n+j]", "b[(base+y)*k+j]")],
    "gemm: A tail unguarded": [("(i<m && base+x<k)", "(i<m)")],
    "gemm: last partial tile dropped": [("base<k;base+=T", "base+T<=k;base+=T")],
    "gemm: store unguarded": [("    if(i<m && j<n) c[i*n+j]=acc;", "    if(i<m) c[i*n+j]=acc;")],
    "gemm: early return skips barriers": [("    float acc=0;\n", "    float acc=0;\n    if(i>=m || j>=n) return;\n")],
    "transpose: no barrier": [("tile[y][x]=a[(r+y)*n+s+x];\n        __syncthreads();", "tile[y][x]=a[(r+y)*n+s+x];")],
    "transpose: tile not swapped": [("=tile[x][y]", "=tile[y][x]")],
    "transpose: store predicate wrong": [("if(s+y<n && r+x<m) c[", "if(s+y<n) c[")],
    "transpose: wrong output stride": [("c[(s+y)*m+r+x]", "c[(s+y)*n+r+x]")],
    "reduce: no barrier in tree": [("sums[t]+=sums[t+step];\n            __syncthreads();", "sums[t]+=sums[t+step];")],
    "reduce: first shuffle step missing": [("int delta=16", "int delta=8")],
    "reduce: wrong lane collected": [("if(t%32==0) sums", "if(t%32==1) sums")],
    "reduce: partial warp in full-mask shuffle": [("if(t<32) {", "if(t<8) {")],
    "reduce: last block dropped": [("blocks=(n+255)/256;\n            float* dest", "blocks=n/256+(n<256);\n            float* dest")],
    "reduce: buffers not alternated": [("            std::swap(tmp,alt);\n", "")],
    "scratch: allocated but never used": [("n>256?(n+255)/256:size_t(0)", "(n+255)/256")],
    "element: off by one": [("if(i>=n) return;", "if(i>n) return;")],
    "unfused: second launch missing": [("        element<add><<<blocks,256>>>(tmp,b,c,n);\n", "")],
}


def compile_object(source, target, edits=()):
    if source == "gpu":
        code = Path(target).with_suffix(".cpp")
        args = [a for old, new in edits for a in ("--edit", old, new)]
        subprocess.run([sys.executable, str(HERE / "translate.py"), str(ROOT / "src/gpu.cu"), str(code), *args], check=True)
        source = code
    subprocess.run([CXX, *FLAGS, "-c", str(source), "-o", str(target)], check=True, capture_output=True, text=True)
    return str(target)


@unittest.skipUnless(sys.platform.startswith("linux") and CXX, "the emulator needs Linux and a C++17 compiler")
class Emulated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="kf-emu-")
        cls.tmp = Path(cls.scratch.name)
        jobs = {"main": ROOT / "src/main.cpp", "gpu": "gpu", "accuracy": HERE / "accuracy.cpp"}
        with ThreadPoolExecutor(3) as pool:
            cls.objects = dict(zip(jobs, pool.map(lambda kv: compile_object(kv[1], cls.tmp / f"{kv[0]}.o"), jobs.items())))
        cls.exe = cls.link("kf_emulated", cls.objects["main"], cls.objects["gpu"])
        cls.count = 0

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    @classmethod
    def link(cls, name, *objects):
        subprocess.run([CXX, *objects, "-o", str(cls.tmp / name)], check=True)
        return str(cls.tmp / name)

    def bench(self, *args, exe=None, env=None, out=None, timeout=120):
        type(self).count += 1
        out = out or self.tmp / f"run-{self.count}"
        p = subprocess.run([exe or self.exe, "--backend", "cuda", "--suite", "smoke", "--iterations", "1", "--warmup", "0",
                            "--out", str(out), *args], capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "KF_EMU_UNUSED": "1", **(env or {})})
        return p, out

    def model(self, *args):
        path = self.tmp / f"stats-{self.count}.jsonl"
        p, _ = self.bench(*args, env={"KF_EMU_STATS": str(path)})
        self.assertEqual(p.returncode, 0, p.stderr)
        return {r["kernel"]: r for r in map(json.loads, path.read_text().splitlines())}

    def checker(self, *args, accept=True):
        text = io.StringIO()
        report = self.tmp / "check.json"
        with contextlib.redirect_stdout(text):
            code = check.main(["--exe", self.exe, "--backend", "cuda", "--jobs", "8", "--json-report", str(report), *args],
                              _allow_fixture=accept)
        return code, json.loads(report.read_text()), text.getvalue()

    def test_every_variant_passes_the_independent_checker(self):
        code, report, text = self.checker("--all-variants")
        self.assertEqual((code, report["failed"], report["not_run"]), (0, 0, 0), text[-2000:])
        self.assertTrue(report["fixture"])
        self.assertEqual(len(report["coverage"]), 13)
        copies = os.environ.get("KF_EMU_REPORT")
        if copies:
            Path(copies).write_text(json.dumps(report, indent=1))

    def test_real_mode_rejects_the_emulator(self):
        code, report, _ = self.checker("--op", "vector", "--skip-negative", accept=False)
        self.assertEqual(code, 1)
        self.assertEqual(report["passed"], 0)
        p, out = self.bench("--op", "vector")
        self.assertEqual(p.returncode, 0, p.stderr)
        errors = " ".join(verify_results.validate(out).errors)
        for name in ("hardware.json", "benchmarks.json", "samples.json", "run ID"):
            self.assertIn(name, errors)
        self.assertEqual(verify_results.validate(out, allow_fixture=True).errors, [])

    def test_reduction_levels_use_every_allocation(self):
        # 0, 1 and 2 partial levels, with both sides of each block boundary.
        for n in (1, 2, 255, 256, 257, 511, 512, 513, 65535, 65536, 65537, 65793, 200000):
            for variant in ("basic", "warp"):
                p, _ = self.bench("--op", "reduce", "--shape", str(n), "--variant", variant)
                self.assertEqual(p.returncode, 0, f"{n} {variant}: {p.stderr}")

    def test_extreme_aspect_ratios(self):
        for op, shape in (("transpose", "1x5000"), ("transpose", "5000x1"), ("transpose", "33x1000"),
                          ("matmul", "1x1x3000"), ("matmul", "2000x1x3"), ("matmul", "1x2000x3"), ("matmul", "17x16x15"),
                          ("matmul", "64x65x33")):
            p, _ = self.bench("--op", op, "--shape", shape)
            self.assertEqual(p.returncode, 0, f"{op} {shape}: {p.stderr}")

    def test_allocation_failure_is_a_clean_skip(self):
        for op, variant, allocations in (("reduce", "warp", 4), ("vector", "unfused", 4), ("matmul", "tiled", 3)):
            for n in range(1, allocations + 1):
                shape = "65537" if op != "matmul" else "33x17x65"
                p, out = self.bench("--op", op, "--variant", variant, "--shape", shape, 
                                    env={"KF_EMU_FAIL_ALLOC": str(n), "KF_EMU_UNUSED": ""})
                self.assertEqual(p.returncode, 3, f"{op} allocation {n}: {p.stderr}")  # 86 would mean a leak
                rows = json.loads((out / "benchmarks.json").read_text())["rows"]
                self.assertEqual([(r["status"], r["correct"]) for r in rows], [("skipped", False)])
                self.assertIn("out of memory", rows[0]["reason"])

    def test_coarse_event_clock_keeps_the_other_scopes(self):
        # A 1-hour tick makes every event interval zero, while the host clock still works.
        p, out = self.bench("--op", "vector", "--variant", "fused", env={"KF_EMU_TICK_MS": "3600000"})
        self.assertEqual(p.returncode, 0, p.stderr)
        rows = {r["scope"]: r for r in json.loads((out / "benchmarks.json").read_text())["rows"]}
        self.assertEqual({s: r["status"] for s, r in rows.items()},
                         {"kernel": "skipped", "h2d": "skipped", "d2h": "skipped", "end_to_end": "ok"})
        self.assertIn("timer", rows["kernel"]["reason"])
        self.assertEqual(verify_results.validate(out, allow_fixture=True).errors, [])

    def test_modelled_memory_access_patterns(self):
        t = self.model("--op", "transpose", "--shape", "256x256")
        full = t["transpose<32,0>"]
        self.assertEqual(full["bank_replays"], 31 * 256 * 256 // 32)  # 32 lanes, one bank
        self.assertEqual(t["transpose<32,1>"]["bank_replays"], 0)     # stride 33 touches 32 banks
        self.assertLess(t["transpose<16,1>"]["bank_replays"], t["transpose<16,0>"]["bank_replays"])
        self.assertGreater(t["transpose<16,1>"]["bank_replays"], 0)   # stride 17 still collides once per warp
        self.assertEqual(t["transpose<16,-1>"]["store_sectors"], 8 * full["store_sectors"] // 2)
        self.assertEqual(full["store_sectors"], 256 * 256 * 4 // 32)  # every store fully coalesced
        g = self.model("--op", "matmul", "--shape", "64x64x64")
        naive, tiled, tiled32 = (g[f"gemm<{x}>"] for x in ("16,false", "16,true", "32,true"))
        self.assertEqual(tiled["load_sectors"], 2 * tiled32["load_sectors"])
        self.assertGreater(naive["load_sectors"], 5 * tiled["load_sectors"])
        self.assertEqual(tiled["bank_replays"] + tiled32["bank_replays"], 0)
        r = self.model("--op", "reduce", "--shape", "65536")
        self.assertEqual(r["partial<false>"]["barriers"], 9 * r["partial<true>"]["barriers"])
        self.assertEqual(r["partial<false>"]["load_sectors"], r["partial<true>"]["load_sectors"])
        v = self.model("--op", "vector", "--shape", "65536")
        two = sum(v[f"element<{k}>"][m] for k in ("scale", "add") for m in ("load_sectors", "store_sectors"))
        one = sum(v["element<fused>"][m] for m in ("load_sectors", "store_sectors"))
        self.assertEqual(two * 3, one * 5)                            # 5N against 3N words
        if os.environ.get("KF_EMU_MODEL"):
            Path(os.environ["KF_EMU_MODEL"]).write_text(json.dumps(
                {"note": "Modelled address patterns from an emulator. Not profiler data.",
                 "transpose 256x256": t, "matmul 64x64x64": g, "reduce 65536": r, "vector 65536": v}, indent=1))

    def test_inexact_inputs_stay_inside_the_rounding_bound(self):
        exe = self.link("accuracy", self.objects["accuracy"], self.objects["gpu"])
        p = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("inexact results", p.stdout)

    def test_every_mutant_is_noticed(self):
        def attempt(item):
            n, (name, edits) = item
            exe = self.link(f"mutant-{n}", self.objects["main"], compile_object("gpu", self.tmp / f"mutant-{n}.o", edits))
            for k, case in enumerate((["--op", "all"], ["--op", "reduce", "--shape", "65537"],
                                      ["--op", "vector", "--shape", "256"], ["--op", "transpose", "--shape", "33x64"])):
                p, _ = self.bench(*case, exe=exe, out=self.tmp / f"mutant-{n}-{k}")
                if p.returncode:
                    return name, (p.stderr.strip().splitlines() or ["?"])[-1]
            return name, None
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            results = list(pool.map(attempt, enumerate(MUTANTS.items())))
        if os.environ.get("KF_EMU_MUTANTS"):
            Path(os.environ["KF_EMU_MUTANTS"]).write_text("\n".join(f"{n}: {w}" for n, w in results) + "\n")
        self.assertEqual([name for name, why in results if why is None], [])


if __name__ == "__main__":
    unittest.main()
