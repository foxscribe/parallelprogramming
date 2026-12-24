
#!/usr/bin/env python3

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RAW_CSV = "raw_results_pi.csv"
RESULTS_CSV = "results_pi.csv"
PLOT_FILE = "benchmark_pi.png"

MODES = ["single", "parallel", "critical", "atomic", "reduction"]


# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pi approximation OpenMP benchmark"
    )

    parser.add_argument(
        "executable",
        type=Path,
        nargs="?",
        help="Path to the benchmark executable"
    )

    parser.add_argument(
        "--from-csv",
        type=Path,
        metavar="FILE",
        help="Generate results and graphs from existing raw CSV"
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=5
    )

    parser.add_argument(
        "--precision",
        type=int,
        default=20_000_000
    )

    return parser.parse_args()


# ============================================================
# Benchmark execution
# ============================================================

def run_benchmark(executable, mode, precision, threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"

    command = [
        str(executable),
        "--mode", mode,
        "--precision", str(precision)
    ]

    result = subprocess.run(
        command,
        env=env,
        capture_output=True,
        text=True,
        check=True
    )

    lines = result.stdout.strip().splitlines()

    if len(lines) != 1:
        raise RuntimeError(
            f"Expected one CSV line, got: {result.stdout!r}"
        )

    fields = next(csv.reader(lines))

    if len(fields) != 5:
        raise RuntimeError(
            f"Invalid CSV output: {result.stdout!r}"
        )

    result_pi = float(fields[0])
    reported_precision = int(fields[1])
    reported_mode = fields[2]
    reported_threads = int(fields[3])
    elapsed_ms = float(
        fields[4].strip().removesuffix("ms")
    )

    if (
            reported_threads != threads
            or reported_mode != mode
            or reported_precision != precision
    ):
        raise RuntimeError(
            "Program returned unexpected parameters"
        )

    if not math.isfinite(result_pi):
        raise RuntimeError("Program returned invalid pi value")

    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise RuntimeError("Program returned invalid execution time")

    return result_pi, elapsed_ms


# ============================================================
# CSV handling
# ============================================================

def save_raw_results(results, filename=RAW_CSV):
    if not results:
        raise ValueError("No benchmark results to save")

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "pi",
                "delta",
                "threads",
                "repetition",
                "mode",
                "ms"
            ]
        )

        writer.writeheader()
        writer.writerows(results)


def load_raw_results(filename):
    if not filename.is_file():
        raise FileNotFoundError(
            f"CSV file does not exist: {filename}"
        )

    results = []

    with open(filename, newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "pi",
            "delta",
            "threads",
            "repetition",
            "mode",
            "ms"
        }

        if not reader.fieldnames or not required.issubset(
                reader.fieldnames
        ):
            raise ValueError(
                f"CSV must contain columns: {sorted(required)}"
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                entry = {
                    "pi": float(row["pi"]),
                    "delta": float(row["delta"]),
                    "threads": int(row["threads"]),
                    "repetition": int(row["repetition"]),
                    "mode": row["mode"],
                    "ms": float(
                        row["ms"].strip().removesuffix("ms")
                    )
                }

                if not all(
                        math.isfinite(entry[key])
                        for key in ("pi", "delta", "ms")
                ):
                    raise ValueError("Non-finite measurement")

                if entry["delta"] < 0 or entry["ms"] <= 0:
                    raise ValueError("Invalid measurement")

                if entry["threads"] < 1:
                    raise ValueError("Invalid thread count")

                if entry["mode"] not in MODES:
                    raise ValueError("Unknown mode")

                results.append(entry)

            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Invalid CSV data on line {line_number}: {error}"
                ) from error

    if not results:
        raise ValueError("CSV contains no measurements")

    # Verify that all implementations use the same precision/result.
    for entry in results:
        if not math.isclose(
                entry["pi"],
                math.pi,
                rel_tol=0,
                abs_tol=entry["delta"] + 1e-14
        ):
            raise ValueError(
                "CSV contains inconsistent pi/delta measurements"
            )

    # Ensure every configuration has the same number of repetitions.
    groups = defaultdict(list)

    for entry in results:
        groups[(entry["threads"], entry["mode"])].append(
            entry["repetition"]
        )

    repetition_counts = {
        len(values) for values in groups.values()
    }

    if len(repetition_counts) != 1:
        raise ValueError(
            "Configurations have different repetition counts"
        )

    print("=" * 75)
    print("LOADED EXISTING BENCHMARK RESULTS")
    print("=" * 75)
    print(f"File: {filename.resolve()}")
    print(f"Measurements: {len(results)}")
    print(f"Thread counts: {sorted({r['threads'] for r in results})}")
    print(f"Modes: {sorted({r['mode'] for r in results})}")
    print(f"Repetitions per configuration: {repetition_counts.pop()}")
    print("=" * 75)

    return results


# ============================================================
# Benchmark execution loop
# ============================================================

def benchmark(args):
    if args.executable is None:
        raise ValueError(
            "An executable is required unless --from-csv is used"
        )

    executable = args.executable.resolve()

    if not executable.is_file():
        raise FileNotFoundError(
            f"Executable not found: {executable}"
        )

    if args.repetitions <= 0 or args.precision <= 0:
        raise ValueError(
            "Repetitions and precision must be positive"
        )

    available_cpus = sorted(os.sched_getaffinity(0))

    thread_counts = sorted(set([
        1,
        len(available_cpus)
    ]))

    results = []

    total = (
            len(thread_counts)
            * len(MODES)
            * args.repetitions
    )

    current = 0

    print("=" * 75)
    print("PI APPROXIMATION BENCHMARK")
    print("=" * 75)
    print(f"Executable:  {executable}")
    print(f"Available CPUs: {available_cpus}")
    print(f"Thread counts: {thread_counts}")
    print(f"Precision: {args.precision:,}")
    print(f"Repetitions: {args.repetitions}")
    print(f"Total runs: {total}")
    print("=" * 75)

    for threads in thread_counts:
        print(f"\nTesting with {threads} thread(s)")

        for mode in MODES:
            for repetition in range(1, args.repetitions + 1):
                pi, elapsed_ms = run_benchmark(
                    executable,
                    mode,
                    args.precision,
                    threads
                )

                current += 1

                delta = abs(pi - math.pi)

                results.append({
                    "pi": pi,
                    "delta": delta,
                    "threads": threads,
                    "repetition": repetition,
                    "mode": mode,
                    "ms": elapsed_ms
                })

                print(
                    f"[{current}/{total}] "
                    f"{mode:<10} "
                    f"threads={threads:<3} "
                    f"run={repetition:<3} "
                    f"delta={delta:.6e} "
                    f"time={elapsed_ms:.3f} ms"
                )

    save_raw_results(results)

    print(f"\nRaw measurements saved to {RAW_CSV}")

    return results


# ============================================================
# Aggregation
# ============================================================

def aggregate_results(raw_results):
    groups = defaultdict(list)

    for result in raw_results:
        groups[
            (result["threads"], result["mode"])
        ].append(result)

    thread_counts = sorted({
        result["threads"] for result in raw_results
    })

    modes = [
        mode for mode in MODES
        if any(result["mode"] == mode for result in raw_results)
    ]

    summary = {}

    for threads in thread_counts:
        summary[threads] = {}

        for mode in modes:
            measurements = groups.get((threads, mode), [])

            if not measurements:
                continue

            times = [r["ms"] for r in measurements]
            deltas = [r["delta"] for r in measurements]

            summary[threads][mode] = {
                "ms": statistics.median(times),
                "std": statistics.pstdev(times),
                "min": min(times),
                "max": max(times),
                "delta": statistics.median(deltas),
                "delta_std": statistics.pstdev(deltas),
                "runs": len(measurements)
            }

    # Single-threaded single-mode reference.
    if 1 not in summary or "single" not in summary[1]:
        raise ValueError(
            "CSV must contain a single-threaded single-mode baseline"
        )

    baseline = summary[1]["single"]["ms"]

    for threads in thread_counts:
        for mode in modes:
            if mode not in summary[threads]:
                continue

            result = summary[threads][mode]

            result["speedup"] = baseline / result["ms"]

            result["efficiency"] = (
                    result["speedup"] / threads
            )

    # Save aggregated measurements.
    with open(RESULTS_CSV, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "threads",
                "mode",
                "runs",
                "ms",
                "std_ms",
                "min_ms",
                "max_ms",
                "delta",
                "delta_std",
                "speedup",
                "efficiency"
            ]
        )

        writer.writeheader()

        for threads in thread_counts:
            for mode in modes:
                if mode not in summary[threads]:
                    continue

                result = summary[threads][mode]

                writer.writerow({
                    "threads": threads,
                    "mode": mode,
                    "runs": result["runs"],
                    "ms": result["ms"],
                    "std_ms": result["std"],
                    "min_ms": result["min"],
                    "max_ms": result["max"],
                    "delta": result["delta"],
                    "delta_std": result["delta_std"],
                    "speedup": result["speedup"],
                    "efficiency": result["efficiency"]
                })

    return summary, thread_counts, modes, baseline


# ============================================================
# Console output
# ============================================================

def print_results(summary, thread_counts, modes, baseline):
    print("\n" + "=" * 100)
    print("BENCHMARK SUMMARY")
    print("=" * 100)

    print(
        f"{'Threads':<10}"
        f"{'Mode':<13}"
        f"{'Time (ms)':>14}"
        f"{'Std dev.':>13}"
        f"{'Speedup':>12}"
        f"{'Efficiency':>14}"
        f"{'Delta':>17}"
    )

    print("-" * 100)

    for threads in thread_counts:
        for mode in modes:
            if mode not in summary[threads]:
                continue

            result = summary[threads][mode]

            print(
                f"{threads:<10}"
                f"{mode:<13}"
                f"{result['ms']:>14.3f}"
                f"{result['std']:>13.3f}"
                f"{result['speedup']:>11.2f}x"
                f"{result['efficiency'] * 100:>13.2f}%"
                f"{result['delta']:>17.6e}"
            )

    print("-" * 100)
    print(f"Single-thread baseline: {baseline:.3f} ms")

    fastest = min(
        (
            (summary[t][m]["ms"], t, m)
            for t in thread_counts
            for m in modes
            if m in summary[t]
        )
    )

    print(
        f"Fastest configuration: {fastest[2]} "
        f"with {fastest[1]} thread(s)"
    )

    print(f"Execution time: {fastest[0]:.3f} ms")
    print(f"Speedup: {baseline / fastest[0]:.2f}x")
    print("=" * 100)


# ============================================================
# Visualization
# ============================================================




def generate_graphs(summary, raw_results, thread_counts, modes):
    import statistics
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, SymmetricalLogLocator

    # --------------------------------------------------
    # Prepare data
    # --------------------------------------------------

    colors = {
        threads: color
        for threads, color in zip(
            thread_counts,
            plt.cm.Set2.colors
        )
    }

    def measurements(threads, mode, field):
        return [
            float(r[field])
            for r in raw_results
            if int(r["threads"]) == threads
               and r["mode"] == mode
               and r.get(field) not in (None, "")
        ]

    def median(threads, mode, field):
        values = measurements(threads, mode, field)
        return statistics.median(values) if values else None

    def deviation(threads, mode):
        values = measurements(threads, mode, "ms")
        return statistics.stdev(values) if len(values) > 1 else 0.0

    baseline = median(1, "single", "ms")

    if baseline is None or baseline <= 0:
        raise ValueError(
            "Missing or invalid single-threaded baseline"
        )

    times = {}
    speedups = {}
    efficiencies = {}
    errors = {}

    for threads in thread_counts:
        times[threads] = []
        speedups[threads] = []
        efficiencies[threads] = []
        errors[threads] = []

        for mode in modes:
            elapsed = median(threads, mode, "ms")

            # Prefer the stored delta; calculate it from pi
            # when the CSV does not contain a delta column.
            delta_values = measurements(threads, mode, "delta")

            if delta_values:
                delta = statistics.median(delta_values)
            else:
                pi_values = measurements(threads, mode, "pi")
                delta = (
                    statistics.median(abs(v - np.pi) for v in pi_values)
                    if pi_values else None
                )

            times[threads].append(elapsed)

            speedups[threads].append(
                baseline / elapsed
                if elapsed is not None and elapsed > 0
                else None
            )

            efficiencies[threads].append(
                baseline / elapsed / threads * 100
                if elapsed is not None and elapsed > 0
                else None
            )

            errors[threads].append(delta)

    # --------------------------------------------------
    # Appearance
    # --------------------------------------------------

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
    })

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 11),
        constrained_layout=False
    )

    fig.suptitle(
        "Pi Approximation — OpenMP Benchmark",
        fontsize=19,
        fontweight="bold"
    )

    # Reserve room for the title and footer.
    fig.subplots_adjust(
        left=0.12,
        right=0.96,
        top=0.91,
        bottom=0.14,
        hspace=0.42,
        wspace=0.30
    )

    y = np.arange(len(modes))
    bar_height = 0.32

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------

    def style_axis(ax, title, xlabel):
        ax.set_title(title, pad=12)
        ax.set_xlabel(xlabel)
        ax.set_yticks(y)
        ax.set_yticklabels(modes)
        ax.invert_yaxis()

        ax.grid(
            axis="x",
            alpha=0.25,
            linestyle="--"
        )

        ax.set_axisbelow(True)

    def annotate_bar(ax, bar, value, label, offset=7):
        ax.annotate(
            label,
            (
                value,
                bar.get_y() + bar.get_height() / 2
            ),
            xytext=(offset, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            clip_on=False
        )

    def thread_offset(index, count, spacing=0.32):
        return (index - (count - 1) / 2) * spacing

    def add_thread_legend(ax, threads_to_show):
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [0], [0],
                marker="s",
                linestyle="none",
                markersize=8,
                markerfacecolor=colors[t],
                markeredgecolor="#555555",
                label=f"{t} thread(s)"
            )
            for t in threads_to_show
        ]

        ax.legend(
            handles=handles,
            loc="best",
            frameon=True,
            framealpha=0.95
        )

    # --------------------------------------------------
    # 1. Execution time
    # --------------------------------------------------

    ax = axes[0, 0]

    all_times = []

    for index, threads in enumerate(thread_counts):
        offset = thread_offset(
            index,
            len(thread_counts)
        )

        values = times[threads]

        std_values = [
            deviation(threads, mode)
            for mode in modes
        ]

        valid = [
            (i, value, std_values[i])
            for i, value in enumerate(values)
            if value is not None and value > 0
        ]

        if not valid:
            continue

        positions = [
            y[i] + offset
            for i, _, _ in valid
        ]

        heights = [
            value
            for _, value, _ in valid
        ]

        errors_std = [
            std
            for _, _, std in valid
        ]

        all_times.extend(
            value + std
            for value, std in zip(heights, errors_std)
        )

        bars = ax.barh(
            positions,
            heights,
            height=bar_height * 0.85,
            color=colors[threads],
            edgecolor="#555555",
            linewidth=0.6,
            label=f"{threads} thread(s)",
            zorder=3
        )

        # Standard deviation error bars.
        ax.errorbar(
            heights,
            positions,
            xerr=errors_std,
            fmt="none",
            ecolor="#333333",
            capsize=3,
            linewidth=1,
            zorder=4
        )

        # Labels go beyond the error-bar caps.
        for bar, value, std in zip(
                bars,
                heights,
                errors_std
        ):
            annotate_bar(
                ax,
                bar,
                value + std,
                f"{value:,.1f} ms",
                offset=7
            )

    if all_times:
        ax.set_xscale("log")

        ax.set_xlim(
            min(
                value
                for values in times.values()
                for value in values
                if value is not None and value > 0
            ) / 2,
            max(all_times) * 2.5
        )

    style_axis(
        ax,
        "Execution Time",
        "Median execution time (ms, logarithmic scale)"
    )

    add_thread_legend(ax, thread_counts)

    # --------------------------------------------------
    # 2. Speedup
    # --------------------------------------------------

    ax = axes[0, 1]

    all_speedups = [
        value
        for values in speedups.values()
        for value in values
        if value is not None and value > 0
    ]

    for index, threads in enumerate(thread_counts):
        offset = thread_offset(
            index,
            len(thread_counts)
        )

        values = speedups[threads]

        valid = [
            (i, value)
            for i, value in enumerate(values)
            if value is not None and value > 0
        ]

        if not valid:
            continue

        positions = [
            y[i] + offset
            for i, _ in valid
        ]

        heights = [
            value
            for _, value in valid
        ]

        bars = ax.barh(
            positions,
            heights,
            height=bar_height * 0.85,
            color=colors[threads],
            edgecolor="#555555",
            linewidth=0.6,
            label=f"{threads} thread(s)",
            zorder=3
        )

        for bar, value in zip(bars, heights):
            annotate_bar(
                ax,
                bar,
                value,
                f"{value:.2f}x"
            )

    # Symmetric logarithmic scale:
    # preserves zero while making small values visible.
    ax.set_xscale(
        "symlog",
        linthresh=0.25,
        linscale=1
    )

    max_speedup = max(all_speedups, default=1)

    ax.set_xlim(
        0,
        max(1.3, max_speedup * 1.5)
    )

    ax.axvspan(
        0,
        1,
        color="#e76f51",
        alpha=0.07,
        zorder=0
    )

    ax.axvline(
        1,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="No speedup (1x)",
        zorder=2
    )

    ax.axvline(
        max(thread_counts),
        color="#16803c",
        linestyle=":",
        linewidth=1.7,
        label=f"Ideal speedup ({max(thread_counts)}x)",
        zorder=2
    )

    style_axis(
        ax,
        "Speedup",
        "Speedup relative to single-threaded execution"
    )

    # Include both thread counts and reference lines.
    from matplotlib.lines import Line2D

    speedup_legend = [
        Line2D(
            [0], [0],
            marker="s",
            linestyle="none",
            markerfacecolor=colors[t],
            markeredgecolor="#555555",
            label=f"{t} thread(s)"
        )
        for t in thread_counts
    ]

    speedup_legend.extend([
        Line2D(
            [0], [0],
            color="#333333",
            linestyle="--",
            label="No speedup (1x)"
        ),
        Line2D(
            [0], [0],
            color="#16803c",
            linestyle=":",
            label=f"Ideal ({max(thread_counts)}x)"
        )
    ])

    ax.legend(
        handles=speedup_legend,
        loc="best",
        fontsize=8
    )

    # --------------------------------------------------
    # 3. Parallel efficiency
    # --------------------------------------------------

    ax = axes[1, 0]

    # Exclude single-threaded runs: they provide no
    # meaningful information about parallel efficiency.
    parallel_threads = [
        threads
        for threads in thread_counts
        if threads > 1
    ]

    parallel_modes = [
        mode
        for mode in modes
        if mode != "single"
    ]

    parallel_y = np.arange(len(parallel_modes))

    all_efficiencies = [
        efficiencies[threads][modes.index(mode)]
        for threads in parallel_threads
        for mode in parallel_modes
        if efficiencies[threads][modes.index(mode)] is not None
           and efficiencies[threads][modes.index(mode)] > 0
    ]

    for index, threads in enumerate(parallel_threads):
        offset = thread_offset(
            index,
            len(parallel_threads)
        )

        values = [
            efficiencies[threads][modes.index(mode)]
            for mode in parallel_modes
        ]

        valid = [
            (i, value)
            for i, value in enumerate(values)
            if value is not None and value > 0
        ]

        if not valid:
            continue

        positions = [
            parallel_y[i] + offset
            for i, _ in valid
        ]

        heights = [
            value
            for _, value in valid
        ]

        bars = ax.barh(
            positions,
            heights,
            height=bar_height * 0.85,
            color=colors[threads],
            edgecolor="#555555",
            linewidth=0.6,
            label=f"{threads} thread(s)",
            zorder=3
        )

        for bar, value in zip(bars, heights):
            annotate_bar(
                ax,
                bar,
                value,
                f"{value:.2f}%"
            )

    ax.set_xscale(
        "symlog",
        linthresh=5,
        linscale=1
    )

    max_efficiency = max(
        all_efficiencies,
        default=100
    )

    ax.set_xlim(
        0,
        max(110, max_efficiency * 1.5)
    )

    ax.axvline(
        100,
        color="#16803c",
        linestyle="--",
        linewidth=1.7,
        label="Ideal efficiency (100%)",
        zorder=2
    )

    ax.set_yticks(parallel_y)
    ax.set_yticklabels(parallel_modes)
    ax.invert_yaxis()

    ax.set_title("Parallel Efficiency")
    ax.set_xlabel("Efficiency (%, symmetric-log scale)")

    ax.grid(
        axis="x",
        alpha=0.25,
        linestyle="--"
    )

    ax.legend(loc="best", fontsize=8)

    if not parallel_threads:
        ax.text(
            0.5,
            0.5,
            "No parallel measurements",
            transform=ax.transAxes,
            ha="center",
            va="center"
        )

    # --------------------------------------------------
    # 4. Numerical error — line graph
    # --------------------------------------------------

    ax = axes[1, 1]

    x = np.arange(len(modes))

    positive_errors = [
        value
        for values in errors.values()
        for value in values
        if value is not None and value > 0
    ]

    floor = min(
        positive_errors,
        default=1e-18
    ) / 10

    for threads in thread_counts:
        values = errors[threads]

        plotted = [
            max(value, floor)
            if value is not None else np.nan
            for value in values
        ]

        ax.plot(
            x,
            plotted,
            marker="o",
            markersize=8,
            linewidth=2,
            color=colors[threads],
            markeredgecolor="#444444",
            markeredgewidth=0.7,
            label=f"{threads} thread(s)",
            zorder=3
        )

    ax.set_yscale("log")

    ax.set_xticks(x)
    ax.set_xticklabels(
        modes,
        rotation=15,
        ha="right"
    )

    if positive_errors:
        ax.set_ylim(
            floor / 2,
            max(positive_errors) * 10
        )

    ax.set_title("Numerical Accuracy")

    ax.set_ylabel(
        r"Absolute error $|\pi_{\mathrm{calculated}}-\pi|$"
    )

    ax.grid(
        axis="y",
        which="major",
        alpha=0.3,
        linestyle="--"
    )

    ax.grid(
        axis="y",
        which="minor",
        alpha=0.10
    )

    ax.legend(loc="best")

    # Explain zero values.
    has_zero = any(
        value == 0
        for values in errors.values()
        for value in values
        if value is not None
    )

    if has_zero:
        ax.text(
            0.02,
            0.02,
            "Zero errors are shown at the lower plotting limit.",
            transform=ax.transAxes,
            fontsize=8,
            color="#666666"
        )

    if not positive_errors:
        ax.text(
            0.5,
            0.5,
            "No positive numerical errors",
            transform=ax.transAxes,
            ha="center",
            va="center"
        )

    # --------------------------------------------------
    # Footer
    # --------------------------------------------------

    fig.text(
        0.5,
        0.045,
        "Execution time: median ± standard deviation. "
        "Speedup: relative to single-threaded single-mode execution. "
        "Efficiency: speedup / thread count.",
        ha="center",
        va="center",
        fontsize=9,
        color="#555555"
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    fig.savefig(
        "benchmark_pi.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.3,
        facecolor="white"
    )

    plt.close(fig)

    print("Graph saved to benchmark_pi.png")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    try:
        # Either run the benchmark or load existing results.
        if args.from_csv:
            raw_results = load_raw_results(args.from_csv)
        else:
            raw_results = benchmark(args)

        # Both paths use exactly the same aggregation pipeline.
        summary, thread_counts, modes, baseline = aggregate_results(
            raw_results
        )

        print_results(
            summary,
            thread_counts,
            modes,
            baseline
        )

        generate_graphs(
            summary,
            raw_results,
            thread_counts,
            modes
        )

        print("\nBenchmark complete.")
        print("Generated:")
        print(f"  {RAW_CSV if not args.from_csv else args.from_csv}")
        print(f"  {RESULTS_CSV}")
        print(f"  {PLOT_FILE}")

    except (
            RuntimeError,
            ValueError,
            FileNotFoundError,
            subprocess.CalledProcessError
    ) as error:
        print(f"\nError: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
