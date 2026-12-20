#!/usr/bin/env python3

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def run_benchmark(executable, input_file, output_file,
                  threads, cores, radius):

    cpu_list = ",".join(map(str, cores))

    command = [
        "taskset", "-c", cpu_list,
        str(executable),
        str(input_file),
        str(output_file),
        str(threads),
        str(radius)
    ]

    result = subprocess.run(
        command,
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

    if len(fields) != 4:
        raise RuntimeError(f"Invalid CSV output: {result.stdout!r}")

    reported_threads = int(fields[0])
    reported_radius = int(fields[1])
    hardware_concurrency = int(fields[2])
    elapsed_ms = float(fields[3].strip().removesuffix("ms"))

    if reported_threads != threads or reported_radius != radius:
        raise RuntimeError("Program returned unexpected parameters")

    return hardware_concurrency, elapsed_ms


def main():
    parser = argparse.ArgumentParser(
        description="Multithreaded image blur benchmark"
    )

    parser.add_argument("executable", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)

    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=5)

    args = parser.parse_args()

    if args.repetitions <= 0 or args.radius < 0:
        parser.error("Repetitions must be positive and radius non-negative")

    if not args.executable.is_file():
        parser.error("Executable does not exist")

    if not args.input.is_file():
        parser.error("Input image does not exist")

    available_cpus = sorted(
        __import__("os").sched_getaffinity(0)
    )

    if len(available_cpus) < 4:
        parser.error("At least four available CPUs are required")

    core_counts = [1, 2, 3, 4]
    thread_counts = range(1, 17)

    raw_results = []
    summary = {}

    total = len(core_counts) * len(thread_counts) * args.repetitions
    current = 0

    print(f"Available CPUs: {available_cpus}", file=sys.stderr)
    print(f"Starting {total} benchmark runs...", file=sys.stderr)

    for core_count in core_counts:
        selected_cpus = available_cpus[:core_count]

        summary[core_count] = {}

        print(
            f"\nTesting with {core_count} CPU core(s): "
            f"{selected_cpus}",
            file=sys.stderr
        )

        for threads in thread_counts:
            measurements = []
            hardware_concurrency = None

            for repetition in range(args.repetitions):
                current += 1

                hw, elapsed_ms = run_benchmark(
                    args.executable,
                    args.input,
                    args.output,
                    threads,
                    selected_cpus,
                    args.radius
                )

                if hardware_concurrency is None:
                    hardware_concurrency = hw

                measurements.append(elapsed_ms)

                raw_results.append({
                    "cores": core_count,
                    "threads": threads,
                    "repetition": repetition + 1,
                    "radius": args.radius,
                    "hardware_concurrency": hw,
                    "ms": elapsed_ms
                })

                print(
                    f"[{current}/{total}] "
                    f"cores={core_count}, "
                    f"threads={threads}, "
                    f"run={repetition + 1}: "
                    f"{elapsed_ms:.2f} ms",
                    file=sys.stderr
                )

            median_ms = statistics.median(measurements)

            summary[core_count][threads] = {
                "ms": median_ms,
                "hardware_concurrency": hardware_concurrency
            }

    # Calculate speedup and efficiency.
    for core_count in core_counts:
        baseline = summary[core_count][1]["ms"]

        for threads in thread_counts:
            result = summary[core_count][threads]

            result["speedup"] = baseline / result["ms"]
            result["efficiency"] = result["speedup"] / threads

    # Save individual measurements.
    with open("raw_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=raw_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(raw_results)

    # Save median results and calculated metrics.
    summary_rows = []

    for core_count in core_counts:
        for threads in thread_counts:
            result = summary[core_count][threads]

            summary_rows.append({
                "cores": core_count,
                "threads": threads,
                "radius": args.radius,
                "hardware_concurrency":
                    result["hardware_concurrency"],
                "ms": result["ms"],
                "speedup": result["speedup"],
                "efficiency": result["efficiency"]
            })

    with open("results.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Generate three graphs.
    metrics = [
        ("ms", r"Execution time ($T_N$)", "Time (ms)"),

        ("speedup",
         r"Speedup ($S_N = T_1 / T_N$)",
         "Speedup (x)"),

        ("efficiency",
         r"Efficiency ($E_N = S_N / N = T_1 / (N \cdot T_N)$)",
         "Efficiency")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        for core_count in core_counts:
            x = list(thread_counts)
            y = [
                summary[core_count][n][metric]
                for n in thread_counts
            ]

            ax.plot(
                x, y,
                marker="o",
                label=f"{core_count} core(s)"
            )

        ax.set_title(title)
        ax.set_xlabel("Number of threads (N)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(1, 17))
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Image blur benchmark (radius={args.radius})"
    )

    fig.tight_layout()
    fig.savefig("benchmark.png", dpi=200)

    print("\nBenchmark complete.", file=sys.stderr)
    print("Generated:", file=sys.stderr)
    print("  raw_results.csv", file=sys.stderr)
    print("  results.csv", file=sys.stderr)
    print("  benchmark.png", file=sys.stderr)


if __name__ == "__main__":
    main()
