#!/usr/bin/env python3

import argparse
import csv
import math
import matplotlib.pyplot as plt
import os
import statistics
import subprocess
import sys
from pathlib import Path


def run_benchmark(executable: str, mode: str, precision: int, threads: int):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    command = [
        str(executable),
        "--mode",
        str(mode),
        "--precision",
        str(precision)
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
        raise RuntimeError(f"Invalid CSV output: {result.stdout!r}")

    result_pi = float(fields[0])
    reported_precision = int(fields[1])
    reported_mode = fields[2]
    reported_threads = int(fields[3])
    elapsed_ms = float(fields[4].strip().removesuffix("ms"))

    if reported_threads != threads or reported_mode != mode or reported_precision != precision:
        raise RuntimeError("Program returned unexpected parameters")

    return result_pi, elapsed_ms



def generate_graphs(summary, raw_results, thread_counts, modes):
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 11),
        constrained_layout=True
    )

    fig.suptitle(
        "Pi Approximation — OpenMP Benchmark",
        fontsize=17,
        fontweight="bold"
    )

    x = list(range(len(modes)))
    width = 0.35

    def grouped_bars(ax, values, title, ylabel, log=False):
        for i, threads in enumerate(thread_counts):
            positions = [
                pos + (i - (len(thread_counts) - 1) / 2) * width
                for pos in x
            ]

            bars = ax.bar(
                positions,
                values[threads],
                width=width,
                label=f"{threads} thread(s)",
                color=colors[i],
                edgecolor="black",
                linewidth=0.5
            )

            for bar, value in zip(bars, values[threads]):
                label = (
                    f"{value:.2e}" if value < 0.01
                    else f"{value:.2f}"
                )

                ax.annotate(
                    label,
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=0
                )

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(modes, rotation=20, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        if log:
            ax.set_yscale("log")

        ax.legend()

    # --------------------------------------------------
    # 1. Execution Time
    # --------------------------------------------------

    execution_times = {
        threads: [
            summary[threads][mode]["ms"]
            for mode in modes
        ]
        for threads in thread_counts
    }

    ax = axes[0, 0]

    grouped_bars(
        ax,
        execution_times,
        "Execution Time",
        "Time (ms)",
        log=True
    )

    # --------------------------------------------------
    # 2. Speedup
    # --------------------------------------------------

    speedups = {
        threads: [
            summary[threads][mode]["speedup"]
            for mode in modes
        ]
        for threads in thread_counts
    }

    ax = axes[0, 1]

    grouped_bars(
        ax,
        speedups,
        "Speedup",
        "Speedup (×)"
    )

    ax.axhline(
        1,
        color="black",
        linestyle="-",
        linewidth=1,
        label="Sequential baseline"
    )

    ax.axhline(
        max(thread_counts),
        color="green",
        linestyle="--",
        linewidth=1,
        label="Ideal speedup"
    )

    ax.legend()

    # --------------------------------------------------
    # 3. Parallel Efficiency
    # --------------------------------------------------

    efficiencies = {
        threads: [
            summary[threads][mode]["efficiency"] * 100
            for mode in modes
        ]
        for threads in thread_counts
    }

    ax = axes[1, 0]

    grouped_bars(
        ax,
        efficiencies,
        "Parallel Efficiency",
        "Efficiency (%)"
    )

    ax.axhline(
        100,
        color="green",
        linestyle="--",
        linewidth=1,
        label="Ideal efficiency"
    )

    ax.legend()

    # --------------------------------------------------
    # 4. Numerical Error (Delta)
    # --------------------------------------------------

    ax = axes[1, 1]

    delta_values = {}

    for threads in thread_counts:
        delta_values[threads] = []

        for mode in modes:
            measurements = [
                abs(result["delta"])
                for result in raw_results
                if result["threads"] == threads
                   and result["mode"] == mode
            ]

            delta_values[threads].append(
                statistics.median(measurements)
            )

    positive_deltas = [
        value
        for values in delta_values.values()
        for value in values
        if value > 0
    ]

    # Avoid problems with logarithmic scales if error is exactly zero.
    floor = min(positive_deltas, default=1e-18) / 10

    plotted_deltas = {
        threads: [
            max(value, floor)
            for value in values
        ]
        for threads, values in delta_values.items()
    }

    grouped_bars(
        ax,
        plotted_deltas,
        "Numerical Error",
        r"Absolute error $|\pi_{\mathrm{calculated}}-\pi|$",
        log=True
    )

    ax.set_title("Numerical Error (Delta)", fontsize=13, fontweight="bold")

    # Restore actual zero labels if any values were zero.
    for container, threads in zip(
            ax.containers,
            thread_counts
    ):
        for bar, value in zip(container, delta_values[threads]):
            if value == 0:
                ax.annotate(
                    "0",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8
                )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    fig.savefig(
        "benchmark_pi.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(
        description="Pi approximation benchmark"
    )

    parser.add_argument("executable", type=Path)

    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--precision", type=int, default=20000000)

    args = parser.parse_args()

    if args.repetitions <= 0 or args.precision < 0:
        parser.error("Repetitions must be positive and radius non-negative")

    if not args.executable.is_file():
        parser.error("Executable does not exist")

    available_cpus = sorted(
        __import__("os").sched_getaffinity(0)
    )

    thread_counts = [1, len(available_cpus)]
    modes = ["single", "parallel", "critical", "atomic", "reduction"]

    raw_results = []
    summary = {}

    total = len(thread_counts) * len(modes) * args.repetitions
    current = 0

    print(f"Available CPUs: {available_cpus}")
    print(f"Starting {total} benchmark runs...")

    for thread_count in thread_counts:
        summary[thread_count] = {}

        print(f"\nTesting with {thread_count} thread(s)")

        for mode in modes:
            measurements = []

            for repetition in range(args.repetitions):
                pi, elapsed_ms = run_benchmark(
                    args.executable,
                    mode,
                    args.precision,
                    thread_count
                )

                current += 1

                delta = abs(pi - math.pi)

                measurements.append(elapsed_ms)

                raw_results.append({
                    "pi": pi,
                    "delta": delta,
                    "threads": thread_count,
                    "repetition": repetition + 1,
                    "mode": mode,
                    "ms": elapsed_ms
                })

                print(
                    f"[{current}/{total}] "
                    f"mode={mode} "
                    f"delta={delta}, "
                    f"threads={thread_count}, "
                    f"run={repetition + 1}: "
                    f"{elapsed_ms:.2f}ms"
                )

            median_ms = statistics.median(measurements)

            summary[thread_count][mode] = {
                "ms": median_ms,
                "threads": thread_count
            }

    # Calculate speedup and efficiency.
    for threads in thread_counts:
        baseline = summary[1]["single"]["ms"]

        for mode in modes:
            result = summary[threads][mode]

            result["speedup"] = baseline / result["ms"]
            result["efficiency"] = result["speedup"] / threads

    # Save individual measurements.
    with open("raw_results_pi.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=raw_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(raw_results)

    # Save median results and calculated metrics.
    summary_rows = []

    for threads in thread_counts:
        for mode in modes:
            result = summary[threads][mode]

            summary_rows.append({
                "threads": threads,
                "mode": mode,
                "precision": args.precision,
                "ms": result["ms"],
                "speedup": result["speedup"],
                "efficiency": result["efficiency"]
            })

    with open("results_pi.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    generate_graphs(
        summary,
        raw_results,
        thread_counts,
        modes
    )

    print("\nBenchmark complete.")
    print("Generated:")
    print("  raw_results_pi.csv")
    print("  results_pi.csv")
    print("  benchmark_pi.png")


if __name__ == "__main__":
    main()
