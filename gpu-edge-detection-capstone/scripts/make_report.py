"""Builds docs/CAPSTONE_REPORT.md from docs/report_template.md and the REAL measurements in results/.

Every number in the report comes from results/*.json. Run scripts/generate_results.py (or results.bat) first.
"""

import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_detection import benchmark as bm  # noqa: E402


def _load(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _kind_of(rows, name):
    return next((r["kind"] for r in rows if r["backend"] == name), "cpu").upper()


def _provenance(results):
    s = results["system"]
    quick = " (quick mode: fewer repeats and smaller sizes)" if results.get("quick_mode") else ""
    text = (f"All measurements in this report were produced by `scripts/generate_results.py` on **{s['platform']}** "
            f"(processor: {s['processor']}, {s['cpu_count_logical']} logical CPUs, Python {s['python']}, "
            f"NumPy {s['numpy']}, OpenCV {s['opencv']}) at {s['timestamp']}{quick}. They describe that machine only. "
            f"To obtain numbers for your own PC run `run_all.bat`, which regenerates this report.")
    if "windows" not in s["platform"].lower():
        text += ("  \n> **WARNING: these numbers come from a Linux test machine used while the project was being built, "
                 "NOT from a Windows PC. Run `run_all.bat` on your own computer to replace them with your own "
                 "measurements before you use this report for anything.**")
    return text


def _system_table(results):
    s = results["system"]
    rows = [("Date/time of measurement", s["timestamp"]), ("Operating system", s["platform"]),
            ("Processor", s["processor"]), ("Logical CPUs", s["cpu_count_logical"]), ("Python", s["python"]),
            ("NumPy", s["numpy"]), ("OpenCV", s["opencv"]),
            ("Repeats / warm-up", f"{results['settings']['repeats']} / {results['settings']['warmup']}"),
            ("Process peak memory at end of run (MB)",
             "n/a" if results.get("process_peak_mb_at_end") is None else f"{results['process_peak_mb_at_end']:.0f}")]
    return "| Item | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def _gpu_status(results):
    rep = results["system"]["gpu_report"]
    cuda, ocl = rep["cuda"], rep["opencl"]
    gpus = rep["system_gpus"]
    lines = ["**Hardware / GPU detection on the measured machine**", ""]
    lines.append("* Video controllers reported by the OS: " + (", ".join(gpus) if gpus else "none listed (not Windows or query failed)"))
    lines.append(f"* NVIDIA CUDA: {'available' if cuda['cuda_available'] else 'not available'} - {cuda['reason']}")
    lines.append(f"* OpenCL via OpenCV: device = {ocl['device_name']}, type = {ocl['device_type']}, "
                 f"real GPU = {ocl['is_gpu']} - {ocl['reason']}")
    return "\n".join(lines)


def _backend_table(results):
    seen = []
    for r in results["image"]:
        if r["backend"] not in seen:
            seen.append(r["backend"])
    lines = ["| Backend | Executes on | Status on this machine |", "|---|---|---|"]
    for name in seen:
        lines.append(f"| {name} | {_kind_of(results['image'], name)} | measured |")
    for s in results.get("skipped_backends", []):
        lines.append(f"| {s['name']} | {s['kind'].upper()} | **skipped** (see below) |")
    return "\n".join(lines)


def _skipped(results):
    sk = results.get("skipped_backends", [])
    if not sk:
        return "All backends were available and measured."
    return ("Backends that could not run on this machine. They were **not measured and not simulated**:\n\n"
            + bm.skipped_table_md(sk))


def _agreement_table(agreement):
    if not agreement:
        return "_Only one backend ran, so there is nothing to compare._"
    lines = ["| Reference | Compared backend | Overlay: max diff | Overlay: mean abs diff | Overlay: PSNR (dB) | Overlay: % pixels identical | Edge map: max diff |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for a in agreement:
        o, e = a["overlay"], a["edges"]
        psnr = "identical" if o["psnr_db"] is None else f"{o['psnr_db']:.1f}"
        lines.append(f"| {a['reference']} | {a['backend']} | {o['max_abs_diff']} | {o['mae']:.5f} | {psnr} | "
                     f"{o['pct_pixels_equal']:.3f} | {e['max_abs_diff']} |")
    return "\n".join(lines)


def _test_table(summary):
    if not summary:
        return "_The tests have not been run yet. Run `test.bat`, then regenerate the report._"
    skipped = summary["skipped"]
    text = (f"Run at {summary['timestamp']}: **{summary['tests_run']} tests, {summary['failures']} failures, "
            f"{summary['errors']} errors, {len(skipped)} skipped** -> "
            f"{'PASSED' if summary['passed'] else 'FAILED'}. Full log: `results/test_results.txt`.")
    if skipped:
        text += "\n\nSkipped tests (not failures):\n\n" + "\n".join(f"* `{s['test']}` - {s['reason']}" for s in skipped)
    text += ("\n\nCovered areas: image loading, pre-processing, grayscale conversion, Gaussian filtering, Sobel edge "
             "detection, video processing, CPU performance tooling, GPU availability detection.")
    return text


def _analysis(results):
    rows = results["image"]
    sizes = sorted({(r["width"], r["height"]) for r in rows}, key=lambda s: s[0] * s[1])
    small, large = sizes[0], sizes[-1]
    names = []
    for r in rows:
        if r["backend"] not in names:
            names.append(r["backend"])

    def get(name, size):
        return next((r for r in rows if r["backend"] == name and (r["width"], r["height"]) == size), None)

    out = []
    at_large = [get(n, large) for n in names]
    best = min(at_large, key=lambda r: r["median_ms"])
    out.append(f"* **Fastest at {large[0]}x{large[1]}:** `{best['backend']}` ({best['kind'].upper()}), median "
               f"{best['median_ms']:.2f} ms per image ({best['mpix_per_s']:.1f} Mpixel/s).")
    if "numpy-cpu" in names and "opencv-cpu" in names:
        ratio = get("numpy-cpu", large)["median_ms"] / get("opencv-cpu", large)["median_ms"]
        word = "faster" if ratio >= 1 else "slower"
        shown = ratio if ratio >= 1 else 1 / ratio
        out.append(f"* **Hand-written NumPy vs OpenCV on the CPU:** `opencv-cpu` was {shown:.1f}x {word} than "
                   f"`numpy-cpu` at {large[0]}x{large[1]}. Both run on the CPU. A likely (not separately measured) "
                   f"reason is that OpenCV's native filters are fused and optimised, while NumPy runs one whole-array operation at a time.")
    for n in names:
        a, b = get(n, small), get(n, large)
        px = (large[0] * large[1]) / (small[0] * small[1])
        tr = b["median_ms"] / a["median_ms"]
        scal = tr / px
        if 0.7 <= scal <= 1.4:
            verdict = "close to linear in the number of pixels"
        elif scal < 0.7:
            verdict = "less than linear (fixed per-call overhead is a larger share at small sizes)"
        else:
            verdict = "worse than linear (possible causes, not investigated here: cache misses and memory allocation cost at large sizes)"
        out.append(f"* **Scaling of `{n}`:** pixels grew {px:.1f}x from {small[0]}x{small[1]} to {large[0]}x{large[1]}, "
                   f"time grew {tr:.1f}x - {verdict}.")
    stages = results.get("stages", [])
    for n in names:
        st = [s for s in stages if s["backend"] == n]
        if st:
            total = sum(s["median_ms"] for s in st)
            top = max(st, key=lambda s: s["median_ms"])
            out.append(f"* **Stage costs in `{n}` ({st[0]['width']}x{st[0]['height']}):** `{top['stage']}` took the "
                       f"largest share, {top['median_ms']:.2f} ms = {top['median_ms'] / total * 100:.0f}% of the staged total "
                       f"of {total:.2f} ms.")
    for v in results.get("video", []):
        io_ms = v["read_ms_per_frame"] + v["write_ms_per_frame"]
        out.append(f"* **Video, `{v['backend']}`:** {v['fps_incl_io']:.1f} fps including file I/O, "
                   f"{v['fps_compute_only']:.1f} fps counting compute only; reading and writing took "
                   f"{io_ms:.2f} of {v['incl_io_ms_per_frame']:.2f} ms per frame "
                   f"({io_ms / v['incl_io_ms_per_frame'] * 100:.0f}%). Source video: {v['source_fps']:.0f} fps, "
                   f"so real-time playback speed is {'reached' if v['fps_incl_io'] >= v['source_fps'] else 'not reached'}.")
    noisy = max(rows, key=lambda r: (r["std_ms"] / r["median_ms"]) if r["median_ms"] else 0)
    cv = noisy["std_ms"] / noisy["median_ms"] * 100 if noisy["median_ms"] else 0
    out.append(f"* **Measurement noise:** the largest relative spread was {cv:.0f}% of the median "
               f"(`{noisy['backend']}` at {noisy['width']}x{noisy['height']}). "
               + ("Differences smaller than this should not be over-interpreted." if cv >= 5 else "Timings were stable."))
    mem = ", ".join(f"`{n}` {get(n, large)['traced_peak_mb']:.1f} MB" for n in names)
    out.append(f"* **Peak traced memory at {large[0]}x{large[1]}:** {mem} (Python/NumPy allocations only).")
    gpu_rows = [r for r in rows if r["kind"] == "gpu"]
    if gpu_rows:
        gname = gpu_rows[0]["backend"]
        for size in sizes:
            g, c = get(gname, size), get("opencv-cpu", size)
            if g and c:
                ratio = c["median_ms"] / g["median_ms"]
                out.append(f"* **GPU (`{gname}`) vs `opencv-cpu` at {size[0]}x{size[1]}:** {ratio:.2f}x "
                           f"({'GPU faster' if ratio > 1 else 'GPU slower'}). Includes upload and download.")
        out.append("* **Caveat:** the GPU path uses OpenCV's transparent API; OpenCV does not report which device ran each "
                   "operation, so treat the GPU numbers as indicative.")
    else:
        reasons = "; ".join(f"{s['name']}: {s['reason']}" for s in results.get("skipped_backends", []) if s["kind"] == "gpu")
        out.append("* **GPU:** no GPU backend could run on this machine, therefore **no GPU performance is reported** "
                   f"({(reasons or 'no reason recorded').rstrip('.')}).")
    return "\n".join(out)


def _gpu_result_sentence(results):
    gpu_rows = [r for r in results["image"] if r["kind"] == "gpu"]
    if gpu_rows:
        return "On the machine that produced this report an OpenCL GPU backend could run and was measured (section 11)."
    reasons = "; ".join(s["reason"] for s in results.get("skipped_backends", []) if s["kind"] == "gpu")
    return ("On the machine that produced this report no GPU backend could run "
            f"({reasons or 'unavailable'}), so the report makes no GPU performance claims.")


def _conclusion(results, agreement):
    rows = results["image"]
    large = max(((r["width"], r["height"]) for r in rows), key=lambda s: s[0] * s[1])
    at_large = [r for r in rows if (r["width"], r["height"]) == large]
    best = min(at_large, key=lambda r: r["median_ms"])
    worst = max(at_large, key=lambda r: r["median_ms"])
    text = (f"On the measured machine, `{best['backend']}` ({best['kind'].upper()}) was the fastest backend at "
            f"{large[0]}x{large[1]} ({best['median_ms']:.1f} ms per image), compared with {worst['median_ms']:.1f} ms for "
            f"`{worst['backend']}`. ")
    if agreement:
        mx = max(max(a["overlay"]["max_abs_diff"], a["edges"]["max_abs_diff"]) for a in agreement)
        text += (f"All measured backends produced the same result to within {mx} grey level(s) out of 255, which supports "
                 f"the correctness of the implementations. ")
    if any(r["kind"] == "gpu" for r in rows):
        text += "A GPU backend was measured; its comparison with the CPU is given in section 12. "
    else:
        text += ("No GPU backend could be measured on this machine, so no GPU speed-up is claimed. The main learning objectives "
                 "of the reference project that need NVIDIA hardware (cuDNN, CUDA graphs) were not achievable here and are "
                 "documented as such. ")
    return text.strip()


def build_report(root=ROOT):
    root = Path(root)
    results = _load(root / "results" / "benchmark_results.json")
    if results is None:
        raise SystemExit("results/benchmark_results.json not found. Run scripts/generate_results.py (results.bat) first.")
    agreement = _load(root / "results" / "backend_agreement.json", [])
    summary = _load(root / "results" / "test_summary.json")
    config = _load(root / "project_config.json", {})
    template = (root / "docs" / "report_template.md").read_text(encoding="utf-8")
    first_backend = results["image"][0]["backend"]
    values = {
        "TITLE": config.get("title", "GPU Edge Detection Capstone"),
        "AUTHOR": config.get("author", "Student"),
        "COURSE": config.get("course", ""),
        "DATE": datetime.date.today().isoformat(),
        "PROVENANCE": _provenance(results),
        "SYSTEM_TABLE": _system_table(results),
        "GPU_STATUS": _gpu_status(results),
        "BACKEND_TABLE": _backend_table(results),
        "SKIPPED_TABLE": _skipped(results),
        "IMAGE_TABLE": bm.image_table_md(results["image"]),
        "SPEEDUP_TABLE": bm.speedup_table_md(results["image"]),
        "STAGE_TABLE": bm.stage_table_md(results.get("stages", [])),
        "VIDEO_TABLE": bm.video_table_md(results.get("video", [])),
        "AGREEMENT_TABLE": _agreement_table(agreement),
        "TEST_TABLE": _test_table(summary),
        "ANALYSIS": _analysis(results),
        "GPU_RESULT": _gpu_result_sentence(results),
        "CONCLUSION": _conclusion(results, agreement),
        "MONTAGE_BACKEND": first_backend,
    }
    text = template
    for key, val in values.items():
        text = text.replace("{{" + key + "}}", str(val))
    if "{{" in text:
        raise SystemExit("Unreplaced placeholder left in the report template.")
    out = root / "docs" / "CAPSTONE_REPORT.md"
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Report written: {build_report(ROOT)}")
