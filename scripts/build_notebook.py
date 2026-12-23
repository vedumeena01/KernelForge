#!/usr/bin/env python3
"""Generate notebooks/KernelForge_GPU_Lab.ipynb. Edit the cells here, not there.

  python scripts/build_notebook.py          write the notebook
  python scripts/build_notebook.py --check  exit 1 if the file is out of date
"""
import json
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "notebooks" / "KernelForge_GPU_Lab.ipynb"
CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md("""
# KernelForge GPU Lab

Builds KernelForge from `KernelForge_Final.zip`, checks its numbers independently, measures it and packs the evidence.

1. Use the integrated `KernelForge_Final.zip` as supplied (a freshly assembled `KernelForge_Source.zip` with the same contents also works). It contains `CMakeLists.txt` at the root.
2. Colab: *Runtime > Change runtime type* and pick a GPU if one is offered. Kaggle: attach the ZIP as a dataset and pick an accelerator. Kaggle may unpack it, which is handled. Availability and quota depend on your account; nothing here assumes them.
3. Set the options below and run all cells in order.

Without an NVIDIA GPU and `nvcc`, the notebook runs the **CPU backend only** and says so. That is not a CUDA result.
Any failure stops the notebook with its error visible and writes `KernelForge_DIAGNOSTIC_FAILED.zip`.
""")

code("""
# Options
SOURCE_ZIP = ""         # path to the source ZIP; empty = search, then ask for an upload on Colab
BACKEND = "auto"        # "auto", "cpu" or "cuda" ("cuda" fails if no GPU toolchain is present)
RUN_FULL = True         # True: measure with --suite full. False: report the smoke suite only
CHECK_ORDER = True      # CUDA only: measure again in reverse case order to expose clock or thermal drift
RUN_PROFILING = False   # True: sanitizers, ncu and nsys on every variant; slow
ITERATIONS = 30
WORK_ROOT = "."         # a new kf-lab-* folder is created here
BUILD_TIMEOUT = 1800    # seconds
RUN_TIMEOUT = 3600
""")

md("## Helpers\n\nEach stage records its state. A later stage refuses to run when an earlier one did not finish.")

code('''
import hashlib, json, os, platform, re, shutil, signal, stat, subprocess, sys, tempfile, time, zipfile
from pathlib import Path, PurePosixPath

if sys.version_info < (3, 10):
    raise RuntimeError("Python 3.10 or newer is required")

ROOT = Path(WORK_ROOT).resolve()
LAB = Path(tempfile.mkdtemp(prefix="kf-lab-", dir=ROOT))
OUT = LAB / "evidence"          # only this folder is packed
(OUT / "logs").mkdir(parents=True)
SOURCE = LAB / "source"
STATE = {"stages": {}, "steps": [], "notes": []}


class StepFailed(RuntimeError):
    pass


def redact(text):
    """Remove local folders from text that will be shared."""
    for path, name in ((LAB, "<lab>"), (ROOT, "<work>"), (Path.home(), "~")):
        if len(str(path)) > 3:
            for form in {str(path), path.as_posix()}:
                text = text.replace(form, name)
    return text


def note(text):
    STATE["notes"].append(redact(text))
    print("NOTE:", text)


def pack(name, status):
    """Write the evidence folder to ROOT/name. Never overwrites an older bundle."""
    (OUT / "status.json").write_text(json.dumps({"status": status, **STATE}, indent=1), encoding="utf-8")
    target = ROOT / name
    if target.exists():
        target = ROOT / f"{target.stem}-{LAB.name[7:]}-{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and not p.is_symlink():
                if p.stat().st_size > 200 * 1024 * 1024:
                    print("Left out of the bundle because of its size:", p.relative_to(OUT))
                    continue
                z.write(p, p.relative_to(OUT).as_posix())
    return target


class stage:
    """Record success or failure. On failure pack a diagnostic bundle and re-raise."""

    def __init__(self, name, *needs):
        self.name, self.needs = name, needs

    def __enter__(self):
        missing = [n for n in self.needs if STATE["stages"].get(n) != "passed"]
        if missing:
            raise StepFailed(f"stage '{self.name}' needs: {', '.join(missing)}. Run the earlier cells first.")
        STATE["stages"][self.name] = "running"

    def __exit__(self, kind, error, trace):
        STATE["stages"][self.name] = "failed" if kind else "passed"
        if kind:
            STATE["error"] = redact(f"{self.name}: {kind.__name__}: {error}")
            print("FAILED. Diagnostic bundle:", pack("KernelForge_DIAGNOSTIC_FAILED.zip", "FAILED"))
        return False


def run_step(name, argv, ok=(0,), timeout=600, cwd=None):
    """Run one command, keep its log, and raise unless its exit code is in ok."""
    argv = [str(x) for x in argv]
    log = OUT / "logs" / f"{len(STATE['steps']) + 1:02d}-{name}.txt"
    command = redact(" ".join([Path(argv[0]).name, *argv[1:]]))
    print("$", command)
    group = {} if os.name == "nt" else {"start_new_session": True}
    begin = time.monotonic()
    with open(log, "w+b") as f:
        proc = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, **group)
        try:
            code = proc.wait(timeout)
        except BaseException as exc:       # a timeout, or the stop button
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            code = "timeout"
        f.seek(0)
        text = redact(f.read().decode("utf-8", "replace"))
    log.write_text(text, encoding="utf-8")
    STATE["steps"].append({"name": name, "command": command, "exit": code,
                           "seconds": round(time.monotonic() - begin, 1), "log": log.name})
    print("\\n".join(text.splitlines()[-25:]))
    if code not in ok:
        raise StepFailed(f"{name} ended with {code}; the full log is {log.name}")
    return code
''')

md("""
## Unpack the source

The archive is untrusted input. Unsafe paths, duplicates, links, special files, encryption and oversized content are rejected before anything is written, and extraction uses a fresh folder.
""")

code('''
MAX_FILES, MAX_BYTES = 9000, 192 * 1024 * 1024      # three role archives of at most 64 MiB each


def checked_entries(archive):
    """Validate every entry and return the regular files."""
    seen, files, total = {}, [], 0
    if len(archive.infolist()) > MAX_FILES:
        raise ValueError("too many entries")
    for info in archive.infolist():
        name = info.filename
        parts = name.rstrip("/").split("/")
        if info.orig_filename != name or not name.isascii() or not name.isprintable() or len(name) > 230:
            raise ValueError(f"unsafe name {name!r}")
        if any(p in ("", ".", "..") or p[-1] in ". " or re.search(r'[<>:"\\\\|?*]', p)
               or re.fullmatch(r"(?i)(con|prn|aux|nul|com\\d|lpt\\d)(\\..*)?", p) for p in parts):
            raise ValueError(f"unsafe path {name!r}")
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
            raise ValueError(f"link or special file {name!r}")
        if info.flag_bits & 1:
            raise ValueError("encrypted entry")
        key = "/".join(parts).lower()
        if key in seen:
            raise ValueError(f"duplicate entry {name!r}")
        seen[key] = info.is_dir()
        total += info.file_size
        if total > MAX_BYTES:
            raise ValueError("archive expands to too much data")
        if not info.is_dir():
            files.append(info)
    for key in seen:
        for parent in PurePosixPath(key).parents:
            if seen.get(str(parent)) is False:
                raise ValueError(f"{parent} is both a file and a folder")
    if "CMakeLists.txt" not in {i.filename for i in files}:
        raise ValueError("CMakeLists.txt is not at the archive root; use the ZIP that assemble.py wrote")
    return files


def safe_extract(zip_path, target):
    target = Path(target)
    target.mkdir()                                  # must not exist yet
    with zipfile.ZipFile(zip_path) as archive:
        for info in checked_entries(archive):
            path = target.joinpath(*info.filename.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(path, "xb") as dst:
                left = info.file_size               # do not trust the stream to stop there
                while chunk := src.read(min(1 << 20, left + 1)):
                    left -= len(chunk)
                    if left < 0:
                        raise ValueError(f"{info.filename!r} is larger than declared")
                    dst.write(chunk)


NAMES = ("KernelForge_Final.zip", "KernelForge_Source.zip")
KAGGLE = Path("/kaggle/input")


def zip_of_unpacked_dataset(base):
    """Kaggle can unpack a ZIP dataset. Repack that folder so the same checks apply."""
    roots = [p.parent for p in base.rglob("CMakeLists.txt") if (p.parent / "src/gpu.cu").is_file()]
    if len(roots) != 1:
        return None
    target = LAB / "repacked-source.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(roots[0].rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(roots[0]).as_posix())
    note("The source came from an unpacked dataset folder, so source_sha256 is of a repacked copy.")
    return target


def find_source():
    if SOURCE_ZIP:
        return Path(SOURCE_ZIP)
    for name in NAMES:
        found = [p for base in (ROOT, KAGGLE) if base.is_dir() for p in base.rglob(name) if p.is_file()]
        if len(found) > 1:
            raise ValueError(f"several {name} files found; set SOURCE_ZIP")
        if found:
            return found[0]
    unpacked = zip_of_unpacked_dataset(KAGGLE) if KAGGLE.is_dir() else None
    if unpacked:
        return unpacked
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError(f"{NAMES[0]} not found; set SOURCE_ZIP") from None
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("upload exactly one file")
    return Path(next(iter(uploaded))).resolve()


with stage("unpack"):
    source_zip = find_source()
    safe_extract(source_zip, SOURCE)
    STATE["source_sha256"] = hashlib.sha256(source_zip.read_bytes()).hexdigest()
    print("Extracted", sum(p.is_file() for p in SOURCE.rglob("*")), "files, sha256", STATE["source_sha256"])
''')

md("## Detect the toolchain\n\nOnly tool names, versions and the GPU model are kept. Environment variables are not recorded.")

code('''
with stage("detect", "unpack"):
    if BACKEND not in ("auto", "cpu", "cuda"):
        raise ValueError("BACKEND must be auto, cpu or cuda")
    run_step("discover", [sys.executable, SOURCE / "profiling/kf_profile.py", "discover"])
    TOOLS = json.loads((OUT / "logs" / STATE["steps"][-1]["log"]).read_text(encoding="utf-8"))
    run_step("cmake-version", [shutil.which("cmake") or "cmake", "--version"])
    version = re.search(r"cmake version (\\d+)\\.(\\d+)", (OUT / "logs" / STATE["steps"][-1]["log"]).read_text(encoding="utf-8"))
    if not version or tuple(map(int, version.groups())) < (3, 20):
        raise StepFailed("CMake 3.20 or newer is required")
    HAS_GPU = bool(TOOLS["nvidia-smi"]["version"])
    HAS_CUDA = HAS_GPU and TOOLS["nvcc"]["available"]
    if BACKEND == "cuda" and not HAS_CUDA:
        raise StepFailed(f"BACKEND is cuda, but GPU={HAS_GPU} and nvcc={TOOLS['nvcc']['available']}")
    BACKENDS = {"cpu": ["cpu"], "cuda": ["cuda"], "auto": ["cpu"] + ["cuda"] * HAS_CUDA}[BACKEND]
    if "cuda" not in BACKENDS:
        note("CUDA was not executed. " + ("BACKEND is cpu." if BACKEND == "cpu" else
             "No NVIDIA GPU was detected." if not HAS_GPU else "A GPU was detected, but nvcc was not found."))
    (OUT / "software.json").write_text(json.dumps({
        "python": platform.python_version(), "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "tools": {k: {"available": v["available"], "version": v["version"]}
                                                 for k, v in TOOLS.items()}}, indent=1), encoding="utf-8")
    print("Backends:", BACKENDS)
''')

md("## Configure, build and run CTest")

code('''
def local_path(shown):
    """Undo redact() for a tool path that came from a stored log."""
    for path, name in ((LAB, "<lab>"), (ROOT, "<work>"), (Path.home(), "~")):
        if shown.startswith(name):
            return path.as_posix() + shown[len(name):]
    return Path(shown).as_posix()


def cuda_options():
    """Use the nvcc that detection found, even off PATH, and target the visible GPU."""
    options = ["-DCMAKE_CUDA_COMPILER=" + local_path(TOOLS["nvcc"]["path"])]
    smi = local_path(TOOLS["nvidia-smi"]["path"])
    query = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    caps = re.findall(r"^\\s*(\\d+)\\.(\\d+)\\s*$", query.stdout, re.M) if query.returncode == 0 else []
    if caps:                                    # kf_bench uses device 0
        options.append("-DCMAKE_CUDA_ARCHITECTURES=" + "".join(caps[0]))
    else:
        note("The GPU architecture is unknown, so nvcc's default target is used.")
    return options


def executable(backend):
    path = SOURCE / ("build" if backend == "cpu" else "build-gpu") / "bin" / "kf_bench"
    return path.with_suffix(".exe") if os.name == "nt" else path


with stage("build", "detect"):
    for backend in BACKENDS:
        build = executable(backend).parent.parent
        run_step(f"configure-{backend}", ["cmake", "-S", SOURCE, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                                          f"-DKF_ENABLE_CUDA={'ON' if backend == 'cuda' else 'OFF'}",
                                          *(cuda_options() if backend == "cuda" else [])], timeout=BUILD_TIMEOUT)
        run_step(f"build-{backend}", ["cmake", "--build", build, "--config", "Release", "--parallel", "2"], timeout=BUILD_TIMEOUT)
        if not executable(backend).is_file():
            raise StepFailed("the build did not produce bin/kf_bench")
        run_step(f"ctest-{backend}", ["ctest", "--test-dir", build, "-C", "Release", "--output-on-failure"], timeout=RUN_TIMEOUT)
''')

md("""
## Smoke run and independent verification

`check.py` recomputes every element from the dumped inputs. `verify_results.py` recomputes every statistic from raw samples. Exit 4 from `check.py` means partial coverage: it is recorded and is not a full pass.
""")

code('''
PARTIAL = []


def measure(backend, suite, *extra, label=""):
    name = f"{suite}-{backend}{label}"
    folder = OUT / "results" / name
    folder.parent.mkdir(exist_ok=True)
    shutil.rmtree(folder, ignore_errors=True)
    run_step(name, [executable(backend), "--backend", backend, "--op", "all", "--suite", suite,
                                    "--iterations", ITERATIONS, *extra, "--out", folder], timeout=RUN_TIMEOUT)
    run_step(f"verify-{name}", [sys.executable, SOURCE / "qa/verify_results.py", folder])


with stage("verify", "build"):
    PARTIAL.clear()
    for backend in BACKENDS:
        measure(backend, "smoke")
        code = run_step(f"check-{backend}", [sys.executable, SOURCE / "qa/check.py", "--exe", executable(backend),
                                             "--backend", backend, "--jobs", "1" if backend == "cuda" else "2", "--all-variants",
                                             "--json-report", OUT / f"check-{backend}.json"],
                        ok=(0, 4), timeout=RUN_TIMEOUT)
        if code == 4:
            PARTIAL.append(backend)
            note(f"Numerical verification of {backend} is PARTIAL, not a full pass.")
''')

md("## Measure\n\nHosted machines are shared, so treat the spread (p95, stddev) as part of the result and repeat runs before drawing conclusions.")

code('''
SUITE = "full" if RUN_FULL else "smoke"
RUNS = []
with stage("measure", "verify"):
    if RUN_FULL:
        for backend in BACKENDS:
            measure(backend, "full")
    for backend in BACKENDS:
        RUNS.append(f"{SUITE}-{backend}")
        if backend == "cuda" and CHECK_ORDER:
            measure(backend, SUITE, "--reverse", label="-reverse")
            RUNS.append(f"{SUITE}-{backend}-reverse")
    print("Suite used for the report:", SUITE)
''')

md("## Optional profiling\n\nRuns are kept apart from the benchmarks. Hosted runtimes often deny GPU counters; that becomes a recorded skip. Exit 3 or 4 means that some or all runs were skipped.")

code('''
if not RUN_PROFILING:
    note("Profiling was not requested, so there is no profiler evidence.")
elif "cuda" not in BACKENDS:
    note("Profiling was skipped because CUDA is unavailable.")
else:
    with stage("profile", "measure"):
        shutil.rmtree(OUT / "profiling", ignore_errors=True)
        if run_step("profile", [sys.executable, SOURCE / "profiling/kf_profile.py", "run", "--exe", executable("cuda"),
                                "--out", OUT / "profiling", "--all-variants"], ok=(0, 3, 4), timeout=4 * RUN_TIMEOUT):
            note("Some profiler runs were skipped; see profiling/summary.json.")
''')

md("## Report and plots\n\nPlots are drawn only from folders that pass validation.")

code('''
with stage("report", "measure"):
    argv = [sys.executable, SOURCE / "scripts/make_report.py", "--out", OUT / "report"]
    for name in RUNS:
        argv += ["--run", OUT / "results" / name]
    for backend in BACKENDS:
        argv += ["--check-report", OUT / f"check-{backend}.json"]
    run_step("report", argv)
    report = OUT / "report" / "report.md"
    if STATE["notes"]:
        with open(report, "a", encoding="utf-8") as f:
            f.write("\\n## Run notes\\n\\n" + "".join(f"- {n}\\n" for n in STATE["notes"]))
    try:
        from IPython.display import Image, Markdown, display
    except ImportError:
        print(report.read_text(encoding="utf-8"))
    else:
        display(Markdown(re.sub(r"!\\[.*?\\]\\(.*?\\)", "", report.read_text(encoding="utf-8"))))
        for png in sorted(report.parent.glob("*.png")):
            display(Image(filename=str(png)))
''')

md("## Download the evidence")

code('''
with stage("package", "report"):
    if STATE["stages"].get("profile", "passed") != "passed":
        raise StepFailed("the profiling stage failed")
STATE.pop("error", None)
summary = ("PARTIAL VERIFICATION: " + ", ".join(PARTIAL)) if PARTIAL else "completed for: " + ", ".join(BACKENDS)
RESULTS_ZIP = pack("KernelForge_Results.zip", summary)
print(summary, "->", RESULTS_ZIP)
try:
    from google.colab import files
except ImportError:
    print("Download it from the file browser (Kaggle: the Output tab).")
else:
    files.download(str(RESULTS_ZIP))
''')


def notebook():
    cells = []
    for n, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"kf-{n:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return json.dumps({"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        same = TARGET.is_file() and TARGET.read_text(encoding="utf-8") == notebook()
        print("up to date" if same else "OUT OF DATE")
        sys.exit(not same)
    TARGET.write_text(notebook(), encoding="utf-8", newline="\n")
    print("wrote", TARGET.name)
