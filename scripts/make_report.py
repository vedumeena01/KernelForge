#!/usr/bin/env python3
"""Write report.md and plots from result folders that pass qa/verify_results.py.

  python scripts/make_report.py --run run-cpu [--run run-cuda] --out report

A rejected or synthetic folder produces no table and no plot, and exit 1.
Exit 3 means the folders are valid but hold no measurement. matplotlib is
optional; without it the report says that plots were not drawn.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qa"))
import verify_results as vr  # noqa: E402

INK, MUTED, GRID, BAR, SURFACE = "#191919", "#666666", "#e7e7e7", "#257de0", "#ffffff"
MAX_PANELS = 6


def cell(value):
    text = "" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;").replace("`", "'")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header),
            *("| " + " | ".join(map(cell, r)) + " |" for r in rows), ""]


def plot(rep, label, out):
    """One image per (op, scope). Returns file names, or None without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    groups = {}
    for r in filter(vr.usable, rep.rows):
        groups.setdefault((r["op"], r["scope"]), {}).setdefault(r["shape"], []).append(r)
    names = []
    for (op, scope), shapes in groups.items():
        # Largest problems are the informative ones; the table lists every shape.
        order = sorted(shapes, key=lambda s: vr.math.prod(vr.dimensions(op, s)))[-MAX_PANELS:]
        heights = [len(shapes[s]) + 1.2 for s in order]
        size = 1.3 + 0.36 * sum(heights)
        fig, axes = plt.subplots(len(order), 1, figsize=(8, size), squeeze=False, facecolor=SURFACE,
                                 gridspec_kw={"height_ratios": heights})
        for ax, shape in zip(axes[:, 0], order):
            rows = shapes[shape]
            medians = [r["median_ms"] for r in rows]
            bars = ax.barh(range(len(rows)), medians, height=0.55, color=BAR, zorder=2)
            ax.bar_label(bars, [f"{m:.4g}" for m in medians], padding=4, color=INK, fontsize=9)
            ax.set_yticks(range(len(rows)), [r["variant"] + (" (baseline)" if r["variant"] == vr.baseline_name(r) else "")
                                             for r in rows], color=INK, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, max(medians) * 1.15)
            ax.set_title(shape, loc="left", fontsize=10, color=INK)
            ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
            ax.tick_params(length=0, labelsize=8, labelcolor=MUTED, axis="x")
            for side in ax.spines.values():
                side.set_visible(False)
        axes[-1, 0].set_xlabel("median time in ms, lower is better (each panel has its own scale)", color=MUTED, fontsize=9)
        first = next(iter(shapes.values()))[0]
        prefix = "TEST ONLY - " if rep.fixture else ""
        fig.suptitle(f"{prefix}{op}, {scope} scope, {first['backend']}: {first['device']}"[:95],
                     x=0.02, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.1 / size))
        name = f"{label}-{op}-{scope}.png"
        fig.savefig(out / name, dpi=130, facecolor=SURFACE)
        plt.close(fig)
        names.append(name)
    return names


def section(rep, label, plots):
    hw = rep.hardware
    lines = [f"## {label}: {hw['backend']} on {cell(hw['device'])}", ""]
    facts = []
    for key in vr.HARDWARE:
        value = hw[key]
        if value is None:
            value = ("unknown: not applicable to the CPU backend" if hw["backend"] == "cpu"
                     else "unknown: kf_bench did not report it")
        facts.append((key, value))
    if hw.get("case_order"):
        facts.append(("case_order", hw["case_order"]))
    lines += table(("field", "value"), facts)
    body = []
    for i, r in enumerate(rep.rows):
        speed = rep.speedups.get(i)
        body.append((r["op"], r["shape"], r["variant"], r["scope"], r["status"], r["iterations"], r["median_ms"],
                     r["p95_ms"], r["stddev_ms"], r["gflops"], r["gbps"],
                     f"{speed:.3f}x of {vr.baseline_name(r)}" if speed else "", r["reason"]))
    lines += table(("op", "shape", "variant", "scope", "status", "n", "median ms", "p95 ms", "stddev ms",
                    "GFLOP/s", "effective GB/s", "speedup", "reason"), body)
    if plots is None:
        lines += ["Plots were not drawn because matplotlib is not installed.", ""]
    else:
        lines += [f"![{name[:-4]}]({name})\n" for name in plots]
    if rep.slowdowns:
        lines += ["Slower than the matched baseline: " +
                  ", ".join(cell(f"{rep.rows[i]['op']} {rep.rows[i]['shape']} {rep.rows[i]['variant']}")
                            for i in rep.slowdowns) + ".", ""]
    if rep.notes:
        lines += ["- " + cell(n) for n in rep.notes] + [""]
    if rep.warnings:
        lines += ["Validator warnings:", "", *("- " + cell(w) for w in rep.warnings), ""]
    return lines


def order_section(reports):
    """Compare speedups of a forward and a --reverse run made on the same device."""
    pairs = [(f, r) for f in reports for r in reports
             if f.measured and r.measured and f.hardware.get("case_order") == "forward" and r.hardware.get("case_order") == "reverse"
             and all(f.hardware.get(k) == r.hardware.get(k) for k in ("backend", "device", "compiler", "flags", "seed"))]
    lines = []
    for fwd, rev in pairs:
        key = ("op", "shape", "variant", "scope")
        back = {tuple(rev.rows[i][k] for k in key): s for i, s in rev.speedups.items()}
        body = []
        for i, s in fwd.speedups.items():
            name = tuple(fwd.rows[i][k] for k in key)
            if name in back:
                t = back[name]
                sensitive = abs(s - t) > 0.1 * min(s, t) or (s < 1) != (t < 1)
                body.append((*name, f"{s:.3f}x", f"{t:.3f}x", "ORDER SENSITIVE: do not quote" if sensitive else "agrees within 10%"))
        if body:
            lines += [f"## Order check: {cell(fwd.hardware['device'])}", "",
                      "The same cases ran first to last and last to first. A gain that depends on the order may come from clock "
                      "or thermal drift rather than from the kernel.", "",
                      *table((*key, "forward", "reverse", "verdict"), body)]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="DIR")
    ap.add_argument("--check-report", action="append", default=[], metavar="JSON", help="output of check.py --json-report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if any(not Path(r).is_dir() for r in a.run):
        ap.error("every --run must be an existing folder")
    labels = [Path(r).resolve().name for r in a.run]
    if len(set(labels)) != len(labels):
        ap.error("run folders need distinct names")
    reports = [vr.validate(r) for r in a.run]
    for label, rep in zip(labels, reports):
        rep.fixture = vr.ALLOW_FIXTURE_DEFAULT
        for error in rep.errors:
            print(f"REJECTED {label}: {error}", file=sys.stderr)
    if any(rep.errors for rep in reports):
        print("No report was written.", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# KernelForge run report", ""]
    if vr.ALLOW_FIXTURE_DEFAULT:
        lines += ["**TEST ONLY. Synthetic fixture data, not a measurement.**", ""]
    lines += ["Every statistic below was recomputed from raw samples by qa/verify_results.py. A speedup is the median "
              "of the matched baseline divided by the median of the variant, within one run, device, shape and scope. "
              "CPU and CUDA runs are listed separately and never compared.", ""]
    for name in a.check_report:
        data = json.loads(Path(name).read_text(encoding="utf-8"))
        lines += [f"Independent numerical check, {cell(data['backend'])}: **{cell(data['verdict'])}** "
                  f"({data['passed']} passed, {data['failed']} failed, {data['not_run']} not run).", ""]
    for label, rep in zip(labels, reports):
        lines += section(rep, label, plot(rep, label, out) if rep.measured else [])
    lines += order_section(reports)
    lines += ["Timings alone do not explain a difference. Causes such as bank conflicts, occupancy or memory traffic "
              "need profiler evidence for the same variant and shape.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote report.md" + ("" if any(r.measured for r in reports) else " (no measurements)"))
    return 0 if all(rep.measured for rep in reports) else 3


if __name__ == "__main__":
    sys.exit(main())
