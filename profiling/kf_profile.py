#!/usr/bin/env python3
"""Drive Compute Sanitizer, Nsight Compute and Nsight Systems on kf_bench.

  kf_profile.py discover
  kf_profile.py run --exe build-gpu/bin/kf_bench --out profile-1 [filters]
  kf_profile.py run ... --dry-run      print the commands, execute nothing

Profiled timings are never benchmarks: every kf_bench folder written here gets
a PROFILED_RUN.json marker, and qa/verify_results.py rejects marked folders.
This script never changes driver, permission or security settings.

Exit codes: 0 all planned runs succeeded (or dry run); 1 a sanitizer finding or
a failed run; 2 bad usage; 3 nothing could run; 4 some runs skipped or timed out.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

VARIANTS = {"matmul": ("naive", "tiled"), "transpose": ("naive", "tiled", "padded"),
            "reduce": ("basic", "warp"), "vector": ("unfused", "fused")}
# Optional controls: tiled16/padded16 isolate padding at the naive block size.
EXTRAS = {"matmul": ("tiled32",), "transpose": ("tiled16", "padded16", "copy"), "reduce": (), "vector": ()}
RANK = {"matmul": 3, "transpose": 2, "reduce": 1, "vector": 1}
# Sanitizers are slow and want ragged edges; profilers want enough work.
SMALL = {"matmul": "33x17x65", "transpose": "31x37", "reduce": "1003", "vector": "1003"}
LARGE = {"matmul": "512x512x512", "transpose": "4096x4096", "reduce": "16777216", "vector": "16777216"}
TOOLS = ("nvcc", "nvidia-smi", "ncu", "nsys", "compute-sanitizer")
SANITIZERS = {"memcheck": ["--leak-check", "full"], "racecheck": ["--racecheck-report", "all"],
              "synccheck": [], "initcheck": ["--track-unused-memory"]}
SANITIZER_ERROR = 99
MARKER = "PROFILED_RUN.json"
# Purpose -> ncu sections. Unsupported ones are dropped after --list-sections.
SECTIONS = {
    "execution": ["SpeedOfLight", "ComputeWorkloadAnalysis", "InstructionStats"],
    "memory": ["MemoryWorkloadAnalysis", "MemoryWorkloadAnalysis_Tables"],
    "occupancy": ["Occupancy", "LaunchStats"],  # LaunchStats also holds registers per thread
    "synchronization": ["SchedulerStats", "WarpStateStats"],
    "source": ["SourceCounters"],
}
# Candidates only. A name is requested only if --query-metrics lists it for this
# GPU, so a renamed counter becomes a visible skip rather than a failed run.
METRICS = {
    "bank conflicts": ["l1tex__data_bank_conflicts_pipe_lsu", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared"],
    "device memory": ["dram__bytes_read", "dram__bytes_write"],
    "warp execution": ["smsp__inst_executed", "smsp__thread_inst_executed_per_inst_executed"],
}
STATS_REPORTS = ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "cuda_gpu_trace")


# ------------------------------------------------------------------ discovery
def find_tool(name, env=None):
    env = os.environ if env is None else env
    found = shutil.which(name, path=env.get("PATH", ""))
    if found:
        return found
    windows = os.name == "nt"
    names = [name + ext for ext in ((".exe", ".bat", ".cmd") if windows else ("",))]
    folders = [os.path.join(env[k], "bin") for k in ("CUDA_PATH", "CUDA_HOME") if env.get(k)]
    if windows:
        base = env.get("ProgramFiles", r"C:\Program Files")
        folders += glob.glob(os.path.join(base, "NVIDIA GPU Computing Toolkit", "CUDA", "v*", "bin"))
        folders += glob.glob(os.path.join(base, "NVIDIA Corporation", "Nsight Compute*"))
        folders += glob.glob(os.path.join(base, "NVIDIA Corporation", "Nsight Systems*", "target-windows-x64"))
    else:
        folders += ["/usr/local/cuda/bin", "/usr/lib/wsl/lib"]
        folders += glob.glob("/opt/nvidia/nsight-compute/*") + glob.glob("/opt/nvidia/nsight-systems/*/bin")
    for folder in sorted(folders, reverse=True):
        for n in names:
            path = os.path.join(folder, n)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    return None


def quick(argv, timeout=60):
    """Run a query. Returns (exit code or None, text)."""
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, type(exc).__name__


def discover():
    tools = {}
    for name in TOOLS:
        path = find_tool(name)
        info = {"available": bool(path), "path": path, "version": None}
        if path:
            query = (["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
                     if name == "nvidia-smi" else ["--version"])
            code, text = quick([path, *query])
            lines = [x.strip() for x in text.splitlines() if x.strip()]
            # Banners come first; the line that carries the number matters.
            numbered = [x for x in lines if re.search(r"\d+\.\d+", x)]
            info["version"] = (numbered or lines or [None])[0] if code == 0 else None
            info["query_exit"] = code
        tools[name] = info
    return tools


def parse_metric_names(text):
    return set(re.findall(r"^\s*([a-z][a-z0-9]*__[a-z0-9_]+)", text, re.M))


def supported(ncu, timeout):
    """Return (sections, metrics) actually listed by this ncu; None means unknown."""
    code, text = quick([ncu, "--list-sections"], timeout)
    names = {n for group in SECTIONS.values() for n in group}
    sections = {n for n in names if re.search(rf"\b{n}\b", text)} if code == 0 else None
    code, text = quick([ncu, "--query-metrics"], timeout)
    return sections, (parse_metric_names(text) or None) if code == 0 else None


# ----------------------------------------------------------- command generation
def bench(exe, op, variant, shape, out, iterations):
    return [exe, "--backend", "cuda", "--op", op, "--suite", "smoke", "--variant", variant, "--shape", shape,
            "--iterations", str(iterations), "--warmup", "0", "--out", str(out)]


def sanitizer_command(tool, kind, app):
    return [tool, "--tool", kind, "--error-exitcode", str(SANITIZER_ERROR), *SANITIZERS[kind], *app]


def ncu_command(tool, report, app, sections=None, metrics=None):
    """`sections`/`metrics` are the supported names, or None when unknown."""
    argv = [tool, "--target-processes", "application-only", "--page", "details", "--export", str(report)]
    for group in SECTIONS.values():
        for name in group:
            if sections is None or name in sections:
                argv += ["--section", name]
    chosen = [m for group in METRICS.values() for m in group if metrics and m in metrics]
    if chosen:
        argv += ["--metrics", ",".join(chosen)]
    return argv + app


def nsys_command(tool, report, app):
    return [tool, "profile", "--trace=cuda", "--output", str(report), *app]


def nsys_stats_command(tool, report, output):
    argv = [tool, "stats"]
    for name in STATS_REPORTS:
        argv += ["--report", name]
    return argv + ["--format", "csv", "--output", str(output), str(report)]


def show(argv):
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def redact(text):
    """Hide the home folder in anything that may be shared."""
    home = str(Path.home())
    if len(home) > 3:
        for form in {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}:
            text = re.sub(re.escape(form), "~", text, flags=re.I if os.name == "nt" else 0)
    return text


# ------------------------------------------------------------------ execution
def kill_tree(proc):
    """Stop only the process this script started, with its children."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def execute(argv, log, timeout):
    """Returns (exit code or None on timeout, output)."""
    options = {} if os.name == "nt" else {"start_new_session": True}
    with open(log, "w+b") as f:
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, **options)
        except OSError as exc:
            f.write(f"could not start: {exc}".encode())
            code = -1
        else:
            try:
                code = proc.wait(timeout)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                code = None
            except BaseException:
                kill_tree(proc)
                raise
        f.seek(0)
        text = redact(f.read().decode("utf-8", "replace"))
    Path(log).write_text(text, encoding="utf-8")
    return code, text


PERMISSION = re.compile(r"ERR_NVGPUCTRPERM|insufficient privileges|does not have permission|permission.{0,40}(counter|profil)", re.I)


def classify(kind, code, text):
    """Map one finished run to (status, detail). Never guesses a clean result."""
    if code is None:
        return "timeout", "stopped at the time limit"
    if kind in SANITIZERS:
        if code == SANITIZER_ERROR:
            return "findings", "the sanitizer reported errors"
        errors = [int(n) for n in re.findall(r"ERROR SUMMARY:\s*(\d+) error", text)]
        races = [tuple(map(int, m)) for m in
                 re.findall(r"RACECHECK SUMMARY:\s*(\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)", text)]
        leaks = [int(n) for n in re.findall(r"LEAK SUMMARY:\s*(\d+) bytes", text)]
        if any(errors) or any(any(r) for r in races) or any(leaks):
            return "findings", "nonzero count in the sanitizer summary"
        if code == 3:
            return "unavailable", "kf_bench reported no usable backend"
        if code != 0:
            return "failed", f"exit {code}"
        if not (races if kind == "racecheck" else errors):
            return "failed", "no summary line found, so a clean result is not proven"
        return "passed", "zero findings"
    if PERMISSION.search(text):
        return "skipped", "insufficient permission for GPU counters; see docs/verification/profiling.md"
    if code == 3:
        return "unavailable", "kf_bench reported no usable backend"
    return ("passed", "") if code == 0 else ("failed", f"exit {code}")


def plan(kinds, ops, variant=None, shape=None, extras=False):
    return [(kind, op, v, shape or (SMALL if kind in SANITIZERS else LARGE)[op])
            for kind in kinds for op in ops for v in ([variant] if variant else VARIANTS[op] + EXTRAS[op] * extras)]


def exit_status(statuses):
    if any(s in ("failed", "findings") for s in statuses):
        return 1
    if "passed" not in statuses:
        return 3
    return 0 if all(s == "passed" for s in statuses) else 4


def tool_of(kind):
    return "compute-sanitizer" if kind in SANITIZERS else kind


def run(a, tools):
    ops = [a.op] if a.op else list(VARIANTS)
    kinds = []
    for t in a.tools.split(","):
        kinds += list(SANITIZERS) if t == "sanitizer" else [t]
    cases = plan(kinds, ops, a.variant, a.shape, a.all_variants)
    path = {n: tools[n]["path"] for n in TOOLS}
    out, exe = Path(a.out).resolve(), a.exe
    if a.dry_run:
        print("DRY RUN: nothing is executed and nothing is verified.")
        sections = metrics = None
    else:
        out.mkdir(parents=True, exist_ok=True)
        sections, metrics = supported(path["ncu"], a.timeout) if "ncu" in kinds and path["ncu"] else (None, None)
        for label, wanted, have in (("section", SECTIONS, sections), ("metric", METRICS, metrics)):
            for purpose, names in wanted.items():
                for n in names if "ncu" in kinds and path["ncu"] else ():
                    if have is None or n not in have:
                        print(f"[SKIPPED] ncu {label} {n} ({purpose}): "
                              + ("support unknown" if have is None else "not supported here"))
    results = []
    for n, (kind, op, variant, shape) in enumerate(cases, 1):
        name = f"{n:03d}-{kind}-{op}-{variant}"
        folder = Path(a.out) / name if a.dry_run else out / name
        app = bench(exe, op, variant, shape, folder / "kf_out", 1 if kind == "ncu" or kind in SANITIZERS else 10)
        tool = path[tool_of(kind)] or tool_of(kind)
        if kind in SANITIZERS:
            argv = sanitizer_command(tool, kind, app)
        elif kind == "ncu":
            argv = ncu_command(tool, folder / "report", app, sections, metrics)
        else:
            argv = nsys_command(tool, folder / "report", app)
        if a.dry_run:
            print(redact(show(argv)))
            if kind == "nsys":
                print(redact(show(nsys_stats_command(tool, folder / "report.nsys-rep", folder / "stats"))))
            continue
        if not path[tool_of(kind)]:
            status, detail = "skipped", tool_of(kind) + " was not found"
        else:
            folder.mkdir()
            status, detail = classify(kind, *execute(argv, folder / "output.txt", a.timeout))
            if (folder / "kf_out").is_dir():
                (folder / "kf_out" / MARKER).write_text(json.dumps({"profiled": True, "tool": kind}), encoding="utf-8")
            reports = {"ncu": list(folder.glob("report*.ncu-rep")), "nsys": list(folder.glob("report*.nsys-rep"))}
            if status == "passed" and kind in reports and not reports[kind]:
                status, detail = "failed", "the tool wrote no report file"
            if status == "passed" and kind == "nsys":
                code, _ = execute(nsys_stats_command(tool, reports["nsys"][0], folder / "stats"),
                                  folder / "stats-output.txt", a.timeout)
                if code != 0:
                    status, detail = "failed", "nsys stats could not summarise the report"
        print(f"[{status.upper()}] {name} {shape} {detail}".rstrip(), flush=True)
        results.append({"name": name, "tool": kind, "op": op, "variant": variant, "shape": shape,
                        "status": status, "detail": detail, "command": redact(show(argv))})
    if a.dry_run:
        return 0
    code = exit_status([r["status"] for r in results])
    public = {k: {**v, "path": redact(v["path"]) if v["path"] else None} for k, v in tools.items()}
    (out / "summary.json").write_text(json.dumps({
        "profiled": True, "note": "Not benchmark data. Timings under a profiler are distorted.",
        "tools": public, "exit_code": code, "runs": results}, indent=1), encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in results) for s in sorted({r["status"] for r in results})}
    print(f"{len(results)} planned: {counts}; exit {code}")
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("discover", help="report tools and versions as JSON")
    r = sub.add_parser("run", help="profile individual variants")
    r.add_argument("--exe", required=True)
    r.add_argument("--out", required=True, help="new or empty folder, separate from benchmarks")
    r.add_argument("--tools", default="sanitizer,ncu,nsys",
                   help="comma list of sanitizer, memcheck, racecheck, synccheck, initcheck, ncu, nsys")
    r.add_argument("--op", choices=list(VARIANTS))
    r.add_argument("--variant", help="needs --op; may be a documented extra variant")
    r.add_argument("--all-variants", action="store_true", help="also run the documented optional variants")
    r.add_argument("--shape", help="needs --op")
    r.add_argument("--timeout", type=float, default=600, help="seconds per run")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.action == "discover":
        tools = discover()
        print(json.dumps({k: {**v, "path": redact(v["path"]) if v["path"] else None} for k, v in tools.items()}, indent=1))
        return 0
    bad = set(a.tools.split(",")) - {"sanitizer", "ncu", "nsys", *SANITIZERS}
    if bad:
        ap.error("unknown tool(s): " + ", ".join(sorted(bad)))
    if (a.variant or a.shape) and not a.op:
        ap.error("--variant and --shape need --op")
    if a.variant and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", a.variant):
        ap.error("invalid --variant")
    if a.shape and (not re.fullmatch(r"[1-9]\d*(x[1-9]\d*)*", a.shape) or a.shape.count("x") + 1 != RANK[a.op]):
        ap.error("invalid --shape for " + a.op)
    if a.timeout <= 0:
        ap.error("--timeout must be positive")
    if not a.dry_run:
        exe = next((p for p in (Path(a.exe), Path(a.exe + ".exe")) if p.is_file()), None)
        if exe is None:
            ap.error("executable not found: " + a.exe)
        a.exe = str(exe.resolve())
        if Path(a.out).exists() and (not Path(a.out).is_dir() or any(Path(a.out).iterdir())):
            ap.error("--out must be a new or empty folder")
    return run(a, discover())


if __name__ == "__main__":
    sys.exit(main())
