#!/usr/bin/env python3

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RAW_CSV = "raw_results_primes.csv"
RESULTS_CSV = "results_primes.csv"
PLOT_FILE = "benchmark_prime.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description="OpenMP prime number benchmark and visualization."
    )

    parser.add_argument(
        "--exe",
        default="./prime",
        help="Path to benchmark executable."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10_000_000
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 4
    )

    parser.add_argument(
        "--blocks",
        default="1,10,100,1000,10000"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5
    )

    parser.add_argument(
        "--from-csv",
        metavar="FILE",
        help="Load existing raw results instead of running benchmarks."
    )

    return parser.parse_args()


# ============================================================
# Benchmark execution
# ============================================================

def run_benchmark(exe, mode, limit, threads, block=None):
    command = [
        exe,
        "--mode", mode,
        "--limit", str(limit)
    ]

    if mode == "dynamic":
        command += ["--omp-count", str(block)]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env
    )

    if process.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed:\n{process.stderr}\n{process.stdout}"
        )

    summary = None
    thread_times = {}

    for line in process.stdout.splitlines():
        fields = line.strip().split(",")

        if len(fields) == 5:
            try:
                summary = {
                    "primes": int(fields[0]),
                    "limit": int(fields[1]),
                    "mode": fields[2],
                    "threads": int(fields[3]),
                    "total_ms": float(fields[4])
                }
            except ValueError:
                pass

        elif len(fields) == 2:
            match = re.fullmatch(r"thread_(\d+)", fields[0])

            if match:
                thread_times[int(match.group(1))] = float(fields[1])

    if summary is None:
        raise RuntimeError(
            f"Could not parse program output:\n{process.stdout}"
        )

    summary["thread_times"] = thread_times

    return summary


def make_configs(blocks):
    configs = [
        ("Single", "single", None),
        ("Static", "static", None),
        ("Guided", "guided", None)
    ]

    for block in blocks:
        configs.append((
            f"Dynamic ({block})",
            "dynamic",
            block
        ))

    return configs


def run_benchmarks(args):
    exe = str(Path(args.exe).resolve())

    if not os.path.isfile(exe):
        raise FileNotFoundError(f"Executable not found: {exe}")

    if args.limit < 2 or args.threads < 1 or args.repeats < 1:
        raise ValueError("Invalid benchmark parameters.")

    blocks = [int(x) for x in args.blocks.split(",")]

    if not blocks or any(x <= 0 for x in blocks):
        raise ValueError("Block sizes must be positive.")

    configs = make_configs(blocks)
    rows = []
    expected_primes = None

    print("=" * 75)
    print("OPENMP PRIME NUMBER BENCHMARK")
    print("=" * 75)
    print(f"Executable:  {exe}")
    print(f"Limit:       {args.limit:,}")
    print(f"Threads:     {args.threads}")
    print(f"Repetitions: {args.repeats}")
    print(f"Block sizes: {blocks}")
    print("=" * 75)

    for label, mode, block in configs:
        print(f"\n{label}")

        for repetition in range(1, args.repeats + 1):
            result = run_benchmark(
                exe,
                mode,
                args.limit,
                args.threads,
                block
            )

            if expected_primes is None:
                expected_primes = result["primes"]

            if result["primes"] != expected_primes:
                raise RuntimeError(
                    f"Incorrect prime count in {label}: "
                    f"{result['primes']} != {expected_primes}"
                )

            row = {
                "configuration": label,
                "mode": mode,
                "block_size": block,
                "repetition": repetition,
                "primes": result["primes"],
                "limit": result["limit"],
                "threads": result["threads"],
                "total_ms": result["total_ms"]
            }

            for tid, elapsed in result["thread_times"].items():
                row[f"thread_{tid}_ms"] = elapsed

            rows.append(row)

            print(
                f"  Run {repetition}/{args.repeats}: "
                f"{result['total_ms']:.3f} ms"
            )

    df = pd.DataFrame(rows)
    df.to_csv(RAW_CSV, index=False)

    print(f"\nRaw results saved to {RAW_CSV}")

    return df


# ============================================================
# Load existing data
# ============================================================

def load_raw_results(filename):
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {filename}")

    df = pd.read_csv(path)

    required = {
        "configuration",
        "mode",
        "total_ms",
        "primes"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("CSV contains no benchmark results.")

    df["total_ms"] = pd.to_numeric(
        df["total_ms"], errors="raise"
    )

    df["primes"] = pd.to_numeric(
        df["primes"], errors="raise"
    )

    if (df["total_ms"] <= 0).any():
        raise ValueError("Execution times must be positive.")

    if df["primes"].nunique() != 1:
        raise ValueError(
            "Different configurations produced different prime counts!"
        )

    thread_columns = [
        c for c in df.columns
        if re.fullmatch(r"thread_\d+_ms", c)
    ]

    if not thread_columns:
        raise ValueError(
            "No per-thread measurements found in the CSV."
        )

    print("=" * 75)
    print("LOADING EXISTING BENCHMARK RESULTS")
    print("=" * 75)
    print(f"File: {path.resolve()}")
    print(f"Runs: {len(df)}")
    print(f"Configurations: {df['configuration'].nunique()}")
    print(f"Verified prime count: {int(df['primes'].iloc[0]):,}")
    print("=" * 75)

    return df


# ============================================================
# Aggregation
# ============================================================

def aggregate_results(raw):
    configs = raw["configuration"].drop_duplicates().tolist()

    thread_columns = sorted(
        [
            c for c in raw.columns
            if re.fullmatch(r"thread_\d+_ms", c)
        ],
        key=lambda c: int(re.search(r"\d+", c).group())
    )

    results = []

    for label in configs:
        subset = raw[raw["configuration"] == label]

        times = subset["total_ms"]

        row = {
            "configuration": label,
            "mode": subset["mode"].iloc[0],
            "block_size": (
                subset["block_size"].iloc[0]
                if "block_size" in subset.columns else None
            ),
            "primes": int(subset["primes"].iloc[0]),
            "runs": len(subset),
            "median_ms": times.median(),
            "mean_ms": times.mean(),
            "std_ms": times.std(ddof=0),
            "min_ms": times.min(),
            "max_ms": times.max()
        }

        thread_times = []

        for column in thread_columns:
            values = subset[column].dropna()

            if not values.empty:
                thread_times.append(values.median())
            else:
                thread_times.append(np.nan)

        valid = np.array(thread_times, dtype=float)
        valid = valid[np.isfinite(valid)]

        row["thread_times_ms"] = thread_times

        if len(valid):
            mean = np.mean(valid)

            row["thread_mean_ms"] = mean
            row["thread_min_ms"] = np.min(valid)
            row["thread_max_ms"] = np.max(valid)

            row["imbalance_percent"] = (
                (np.max(valid) - np.min(valid)) / mean * 100
                if mean > 0 else 0
            )

            row["thread_cv_percent"] = (
                np.std(valid) / mean * 100
                if mean > 0 else 0
            )
        else:
            row["thread_mean_ms"] = np.nan
            row["thread_min_ms"] = np.nan
            row["thread_max_ms"] = np.nan
            row["imbalance_percent"] = np.nan
            row["thread_cv_percent"] = np.nan

        results.append(row)

    df = pd.DataFrame(results)

    baseline = df.loc[
        df["mode"] == "single", "median_ms"
    ]

    if baseline.empty:
        raise ValueError(
            "No single-threaded reference configuration found."
        )

    baseline = baseline.iloc[0]

    df["speedup"] = baseline / df["median_ms"]

    df["parallel_efficiency_percent"] = np.where(
        df["mode"] == "single",
        100.0,
        df["speedup"] / df["configuration"].map(
            lambda x: 1
        ) * 100
    )

    df.to_csv(RESULTS_CSV, index=False)

    return df, baseline


# ============================================================
# Console report
# ============================================================

def print_results(df, baseline):
    print("\n" + "=" * 90)
    print("BENCHMARK SUMMARY")
    print("=" * 90)

    print(
        f"{'Configuration':<20}"
        f"{'Time (ms)':>14}"
        f"{'Speedup':>12}"
        f"{'Imbalance':>14}"
        f"{'Std dev.':>12}"
    )

    print("-" * 90)

    for _, row in df.iterrows():
        imbalance = row["imbalance_percent"]

        imbalance_str = (
            f"{imbalance:.1f}%"
            if pd.notna(imbalance) else "N/A"
        )

        print(
            f"{row['configuration']:<20}"
            f"{row['median_ms']:>14.2f}"
            f"{row['speedup']:>11.2f}x"
            f"{imbalance_str:>14}"
            f"{row['std_ms']:>12.2f}"
        )

    fastest = df.loc[df["median_ms"].idxmin()]

    print("-" * 90)
    print(f"Single-thread baseline: {baseline:.2f} ms")
    print(f"Fastest configuration: {fastest['configuration']}")
    print(f"Fastest execution: {fastest['median_ms']:.2f} ms")
    print(f"Speedup: {fastest['speedup']:.2f}x")
    print("=" * 90)


# ============================================================
# Visualization
# ============================================================


def create_graphs(df):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.titlesize": 18
    })

    fig, axes = plt.subplots(
        3, 2,
        figsize=(17, 15),
        gridspec_kw={
            "hspace": 0.48,
            "wspace": 0.35
        }
    )

    fig.suptitle(
        "OpenMP Prime Number Benchmark",
        fontweight="bold",
        y=0.99
    )

    # --------------------------------------------------------
    # Helpers
    # --------------------------------------------------------

    def annotate_bars(ax, bars, values, formatter, log=False):
        """Place labels inside wide bars or outside with safe margins."""

        maximum = max(values) if len(values) else 1

        for bar, value in zip(bars, values):
            if not np.isfinite(value):
                continue

            width = bar.get_width()

            if width > maximum * 0.16:
                ax.annotate(
                    formatter(value),
                    (width, bar.get_y() + bar.get_height() / 2),
                    xytext=(-7, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color="white"
                )
            else:
                ax.annotate(
                    formatter(value),
                    (width, bar.get_y() + bar.get_height() / 2),
                    xytext=(7, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8
                )

    def horizontal_bars(ax, data, values, title, xlabel, formatter,
                        errors=None, log=False):
        y = np.arange(len(data))

        bars = ax.barh(
            y,
            values,
            xerr=errors,
            capsize=3 if errors is not None else 0,
            height=0.65
        )

        ax.set_yticks(y)
        ax.set_yticklabels(data["configuration"])

        ax.set_title(title)
        ax.set_xlabel(xlabel)

        if log:
            ax.set_xscale("log")

        ax.grid(axis="x", alpha=0.3, which="both")
        ax.set_axisbelow(True)

        maximum = max(values) if len(values) else 1

        # Reserve space for annotations and error bars.
        if log:
            ax.set_xlim(left=min(values) * 0.65, right=maximum * 2.0)
        else:
            ax.set_xlim(left=0, right=maximum * 1.30 + 1e-12)

        annotate_bars(ax, bars, values, formatter, log)

    # --------------------------------------------------------
    # 1. Total execution time
    # --------------------------------------------------------

    ax = axes[0, 0]

    ordered = df.sort_values(
        "median_ms",
        ascending=True
    ).reset_index(drop=True)

    horizontal_bars(
        ax,
        ordered,
        ordered["median_ms"].to_numpy(),
        "Total execution time",
        "Execution time (ms, logarithmic scale)",
        lambda x: f"{x:,.1f} ms",
        errors=ordered["std_ms"].fillna(0).to_numpy(),
        log=True
    )

    # --------------------------------------------------------
    # 2. Speedup
    # --------------------------------------------------------

    ax = axes[0, 1]

    ordered = df.sort_values(
        "speedup",
        ascending=True
    ).reset_index(drop=True)

    horizontal_bars(
        ax,
        ordered,
        ordered["speedup"].to_numpy(),
        "Speedup relative to single-threaded execution",
        "Speedup (x)",
        lambda x: f"{x:.2f}x"
    )

    ax.axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Single-thread baseline"
    )

    ax.legend(loc="lower right")

    # --------------------------------------------------------
    # 3. Per-thread workload distribution
    # --------------------------------------------------------

    ax = axes[1, 0]

    parallel = df[df["mode"] != "single"].copy()

    thread_ids = sorted({
        i
        for times in parallel["thread_times_ms"]
        for i, value in enumerate(times)
        if pd.notna(value)
    })

    matrix = []

    for _, row in parallel.iterrows():
        values = np.array(row["thread_times_ms"], dtype=float)
        valid = values[np.isfinite(values)]

        mean = np.mean(valid) if len(valid) else np.nan

        normalized = [
            value / mean if np.isfinite(value) and mean > 0 else np.nan
            for value in values
        ]

        matrix.append(normalized)

    if matrix and thread_ids:
        matrix = np.array(matrix)

        matrix = matrix[:, :max(thread_ids) + 1]

        # Center the color scale at 1.0.
        im = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap="RdYlGn_r",
            vmin=0.5,
            vmax=1.5
        )

        ax.set_yticks(range(len(parallel)))
        ax.set_yticklabels(parallel["configuration"])

        ax.set_xticks(thread_ids)
        ax.set_xticklabels([f"Thread {i}" for i in thread_ids])

        ax.set_title("Per-thread workload distribution")
        ax.set_xlabel("OpenMP thread")
        ax.set_ylabel("Configuration")

        ax.set_xticks(
            np.arange(-0.5, len(thread_ids), 1),
            minor=True
        )
        ax.set_yticks(
            np.arange(-0.5, len(parallel), 1),
            minor=True
        )

        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]

                if np.isfinite(value):
                    ax.text(
                        j, i,
                        f"{value:.2f}x",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black"
                    )

        fig.colorbar(
            im,
            ax=ax,
            label="Relative working time (1.0 = average)",
            fraction=0.046,
            pad=0.04
        )

    else:
        ax.text(
            0.5, 0.5,
            "No parallel thread measurements",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

    # --------------------------------------------------------
    # 4. Coefficient of variation
    # --------------------------------------------------------

    ax = axes[1, 1]

    ax.set_xscale('log')

    ordered = parallel.sort_values(
        "thread_cv_percent",
        ascending=True
    ).reset_index(drop=True)

    values = ordered["thread_cv_percent"].fillna(0).to_numpy()

    horizontal_bars(
        ax,
        ordered,
        values,
        "Thread-time variation (coefficient of variation)",
        "Coefficient of variation (%)",
        lambda x: f"{x:.5f}%"
    )

    # --------------------------------------------------------
    # 5. Maximum thread time / average thread time
    # --------------------------------------------------------

    ax = axes[2, 0]

    ratios = []

    for _, row in parallel.iterrows():
        values = np.array(row["thread_times_ms"], dtype=float)
        valid = values[np.isfinite(values)]

        if len(valid) and np.mean(valid) > 0:
            ratios.append(np.max(valid) / np.mean(valid))
        else:
            ratios.append(np.nan)

    ratio_df = parallel.copy()
    ratio_df["max_mean_ratio"] = ratios

    ratio_df = ratio_df.sort_values(
        "max_mean_ratio",
        ascending=True
    ).reset_index(drop=True)

    horizontal_bars(
        ax,
        ratio_df,
        ratio_df["max_mean_ratio"].fillna(0).to_numpy(),
        "Slowest thread relative to average",
        "Maximum / average thread time",
        lambda x: f"{x:.3f}x"
    )

    ax.axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Perfect balance"
    )

    ax.legend(loc="lower right")

    # --------------------------------------------------------
    # 6. Dynamic block size comparison
    # --------------------------------------------------------

    ax = axes[2, 1]

    dynamic = df[
        df["mode"] == "dynamic"
        ].copy()

    if not dynamic.empty:
        dynamic["block_size"] = pd.to_numeric(
            dynamic["block_size"],
            errors="coerce"
        )

        dynamic = dynamic.dropna(
            subset=["block_size"]
        ).sort_values("block_size")

        if not dynamic.empty:
            x = dynamic["block_size"].to_numpy()

            ax.plot(
                x,
                dynamic["median_ms"],
                marker="o",
                linewidth=2,
                markersize=7,
                label="Total execution time"
            )

            ax.fill_between(
                x,
                np.maximum(
                    0,
                    dynamic["median_ms"].to_numpy()
                    - dynamic["std_ms"].fillna(0).to_numpy()
                ),
                dynamic["median_ms"].to_numpy()
                + dynamic["std_ms"].fillna(0).to_numpy(),
                alpha=0.15
            )

            ax.set_xscale("log")
            ax.set_yscale("log")

            ax.set_xlabel("Dynamic block size")
            ax.set_ylabel("Execution time (ms)")
            ax.set_title("Effect of dynamic block size")

            ax.grid(alpha=0.3, which="both")
            ax.legend()

            for _, row in dynamic.iterrows():
                ax.annotate(
                    f"{row['median_ms']:.1f} ms",
                    (
                        row["block_size"],
                        row["median_ms"]
                    ),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8
                )

    else:
        ax.text(
            0.5, 0.5,
            "No dynamic scheduling results",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

    # --------------------------------------------------------
    # Final formatting
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.012,
        "Lower execution time is better. "
        "Lower thread-time variation indicates more balanced execution. "
        "A maximum/average ratio of 1.0 indicates perfect balance.",
        ha="center",
        fontsize=9
    )

    plt.savefig(
        PLOT_FILE,
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.3
    )

    plt.close(fig)

    print(f"\nGraph saved to {PLOT_FILE}")


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    try:
        if args.from_csv:
            raw = load_raw_results(args.from_csv)
        else:
            raw = run_benchmarks(args)

        df, baseline = aggregate_results(raw)

        print_results(df, baseline)

        create_graphs(df)

        print(f"Aggregated results saved to {RESULTS_CSV}")

    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
