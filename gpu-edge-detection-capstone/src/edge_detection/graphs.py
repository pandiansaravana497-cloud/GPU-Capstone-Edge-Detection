"""Graph generation (matplotlib, no display needed)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .benchmark import BASELINE, STAGE_ORDER, speedups  # noqa: E402

COLORS = {"numpy-cpu": "#4C78A8", "opencv-cpu": "#F58518", "opencv-opencl": "#54A24B"}


def _color(name):
    return COLORS.get(name, "#888888")


def _footer(fig, results):
    sysinfo = results.get("system", {})
    text = f"Measured on: {sysinfo.get('platform', '?')} | Python {sysinfo.get('python', '?')} | OpenCV {sysinfo.get('opencv', '?')}"
    skipped = results.get("skipped_backends", [])
    if skipped:
        text += "\nNot measured (unavailable here): " + ", ".join(f"{s['name']} ({s['kind'].upper()})" for s in skipped)
    fig.text(0.01, 0.005, text, fontsize=7, color="#555555", va="bottom")


def _save(fig, results, path):
    _footer(fig, results)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _backends(rows):
    seen = []
    for r in rows:
        if r["backend"] not in seen:
            seen.append(r["backend"])
    return seen


def plot_time_vs_resolution(results, path):
    rows = results["image"]
    sizes = sorted({(r["width"], r["height"]) for r in rows}, key=lambda s: s[0] * s[1])
    names = _backends(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(1, len(names))
    x = np.arange(len(sizes))
    for i, name in enumerate(names):
        vals = []
        for s in sizes:
            match = [r["median_ms"] for r in rows if r["backend"] == name and (r["width"], r["height"]) == s]
            vals.append(match[0] if match else np.nan)
        kind = next(r["kind"] for r in rows if r["backend"] == name).upper()
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=f"{name} ({kind})", color=_color(name))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{w}x{h}" for w, h in sizes])
    ax.set_yscale("log")
    ax.set_ylabel("Median time per image (ms, log scale)")
    ax.set_title("Edge-detection time per image (lower is better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, results, path)


def plot_speedup(results, path, baseline=BASELINE):
    sp = speedups(results["image"], baseline)
    if not sp:
        return None
    names = _backends(sp)
    sizes = sorted({(r["width"], r["height"]) for r in sp}, key=lambda s: s[0] * s[1])
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        ys = [next((r["speedup"] for r in sp if r["backend"] == name and (r["width"], r["height"]) == s), np.nan)
              for s in sizes]
        kind = next(r["kind"] for r in sp if r["backend"] == name).upper()
        ax.plot([f"{w}x{h}" for w, h in sizes], ys, marker="o", label=f"{name} ({kind})", color=_color(name))
    ax.axhline(1.0, color="#999999", linestyle="--", linewidth=1)
    ax.set_ylabel(f"Speed-up vs {baseline} (higher is better)")
    ax.set_title(f"Speed-up relative to {baseline}")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, results, path)


def plot_stage_profile(results, path):
    rows = results.get("stages", [])
    if not rows:
        return None
    names = _backends(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    bottoms = np.zeros(len(names))
    cmap = plt.get_cmap("tab10")
    for i, stage in enumerate(STAGE_ORDER):
        vals = np.array([next((r["median_ms"] for r in rows if r["backend"] == n and r["stage"] == stage), 0.0)
                         for n in names])
        ax.bar(names, vals, bottom=bottoms, label=stage, color=cmap(i))
        bottoms += vals
    size = f"{rows[0]['width']}x{rows[0]['height']}"
    ax.set_ylabel("Median time (ms)")
    ax.set_title(f"Time spent in each pipeline stage ({size})")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, results, path)


def plot_video_fps(results, path):
    rows = results.get("video", [])
    if not rows:
        return None
    names = [r["backend"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, [r["fps_incl_io"] for r in rows], 0.4, label="including file I/O", color="#4C78A8")
    ax.bar(x + 0.2, [r["fps_compute_only"] for r in rows], 0.4, label="compute only", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['backend']}\n({r['kind'].upper()})" for r in rows])
    ax.set_ylabel("Frames per second (higher is better)")
    ax.set_title(f"Video processing speed ({rows[0]['width']}x{rows[0]['height']}, {rows[0]['frames']} frames)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, results, path)


def plot_memory(results, path):
    rows = results["image"]
    sizes = sorted({(r["width"], r["height"]) for r in rows}, key=lambda s: s[0] * s[1])
    names = _backends(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        ys = [next((r["traced_peak_mb"] for r in rows if r["backend"] == name and (r["width"], r["height"]) == s),
                   np.nan) for s in sizes]
        ax.plot([f"{w}x{h}" for w, h in sizes], ys, marker="s", label=name, color=_color(name))
    ax.set_ylabel("Peak traced memory per image (MB)")
    ax.set_title("Peak Python/NumPy memory while processing one image (tracemalloc; excludes GPU memory)")
    ax.title.set_fontsize(10)
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, results, path)


def make_all_graphs(results, out_dir):
    """Create every graph; returns the list of files written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = [
        plot_time_vs_resolution(results, out_dir / "time_vs_resolution.png"),
        plot_speedup(results, out_dir / "speedup_vs_numpy.png"),
        plot_stage_profile(results, out_dir / "stage_profile.png"),
        plot_video_fps(results, out_dir / "video_fps.png"),
        plot_memory(results, out_dir / "memory_peak.png"),
    ]
    return [str(p) for p in made if p is not None]
