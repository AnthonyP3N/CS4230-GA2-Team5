"""
make_plots.py - simple performance plots from the timing CSV
CS 4230 Social Computing, Group Assignment 2

    python make_plots.py                                  # uses results/results_final.csv
    python make_plots.py results.csv                      # or any CSV written by closeness_mpi.py --csv

Makes four graphs in results/plots:
    execution_time.png   run time of both datasets (log scale, labeled in seconds and minutes)
    speedup.png          speedup S = T(1) / T(P): how many times faster than one process,
                         with the ideal line S = P
    cost.png             parallel cost P * T(P) (total processor time), shown as a
                         multiple of one process's time T(1); 1 means no extra work
    time_per_search.png  bar chart: how long one BFS takes with P processes running,
                         compared with one process running alone
T(P) is the run time with P processes: the median of the runs (the "total" column).
Needs matplotlib:  python -m pip install matplotlib
"""
import csv
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")                      # save files only, no window
import matplotlib.pyplot as plt

csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "results_final.csv")
out_dir = os.path.join("results", "plots")
os.makedirs(out_dir, exist_ok=True)

# Collect every run: times[dataset][P] = [run 1, run 2, ...] (total time), and
# slowest[dataset][P] = the compute time of the slowest rank in each run
times = {}
slowest = {}
with open(csv_path) as f:
    for row in csv.DictReader(f):
        d, p = row["dataset"], int(row["P"])
        times.setdefault(d, {}).setdefault(p, []).append(float(row["total"]))
        slowest.setdefault(d, {}).setdefault(p, []).append(float(row["compute_max"]))

datasets = [d for d in ["facebook", "twitter"] if d in times]
colors = {"facebook": "#1877F2", "twitter": "#2E7D32"}     # Facebook blue, dark green for Twitter
plt.rcParams["font.size"] = 11


def median_times(dataset):
    """P values in order (the first is P = 1) and the median total time at each."""
    procs = sorted(times[dataset])
    return procs, [statistics.median(times[dataset][p]) for p in procs]


def finish(filename, title, ylabel):
    plt.title(title)
    plt.xlabel("Number of processes P")
    plt.ylabel(ylabel)
    # P doubles each step, so a base-2 axis spaces 1, 2, 4, 8, 16 evenly
    plt.xscale("log", base=2)
    plt.xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    plt.minorticks_off()
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=200)
    plt.close()
    print("saved", os.path.join(out_dir, filename))


def time_label(seconds):
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


# 1. Run time. Twitter takes hundreds of times longer than Facebook, so the time axis
#    is a log scale (each step is 10 times longer), labeled in seconds and minutes.
plt.figure(figsize=(4.3, 4.2))
for d in datasets:
    procs, t = median_times(d)
    plt.plot(procs, t, marker="o", color=colors[d], label=d.capitalize())
    # write the first and the last time next to their points
    plt.annotate(time_label(t[0]), (procs[0], t[0]), textcoords="offset points", xytext=(8, 4))
    plt.annotate(time_label(t[-1]), (procs[-1], t[-1]), textcoords="offset points", xytext=(0, 8), ha="right")
plt.yscale("log")
plt.yticks([1, 10, 60, 600, 3600], ["1 s", "10 s", "1 min", "10 min", "1 hour"])
plt.ylim(0.7, 5000)
finish("execution_time.png", "Run time", "Run time (log scale)")

# 2. Speedup S = T(1) / T(P): how many times faster than one process
plt.figure(figsize=(4.3, 4.2))
plt.plot([1, 2, 4, 8, 16], [1, 2, 4, 8, 16], "--", color="gray", label="Ideal (speedup = P)")
for d in datasets:
    procs, t = median_times(d)
    plt.plot(procs, [t[0] / tp for tp in t], marker="o", color=colors[d], label=d.capitalize())
finish("speedup.png", "Speedup", "Speedup (× faster than 1 process)")

# 3. Parallel cost = P * T(P): the total processor time all P processes use. Dividing by the
#    one-process time T(1) puts both datasets on one graph: 1 means no extra work.
plt.figure(figsize=(4.3, 4.2))
plt.axhline(1, linestyle="--", color="gray", label="Same as 1 process")
for d in datasets:
    procs, t = median_times(d)
    plt.plot(procs, [p * tp / t[0] for p, tp in zip(procs, t)], marker="o", color=colors[d], label=d.capitalize())
plt.ylim(bottom=0)
finish("cost.png", "Parallel cost (total processor time)", "Processor time used (× one process)")

# 4. Time per search, compared with one process alone (bar chart).
#    Each process runs n / P searches, so one search takes P * (slowest rank's compute time) / n.
#    Dividing by the same number for P = 1 gives P * compute(P) / compute(1):
#    1 means each search is as fast as when one process runs alone; above 1 means the
#    processes slow each other down by sharing the CPU's cache and memory.
bar_procs = [2, 4, 8, 16]
bar_width = 0.38
plt.figure(figsize=(6.0, 3.6))
for k, d in enumerate(datasets):
    one_process = statistics.median(slowest[d][1])
    values = [p * statistics.median(slowest[d][p]) / one_process for p in bar_procs]
    positions = [i + (k - 0.5) * bar_width for i in range(len(bar_procs))]
    bars = plt.bar(positions, values, bar_width, color=colors[d], label=d.capitalize())
    plt.bar_label(bars, fmt="%.2f", fontsize=9)          # write each value on its bar
plt.axhline(1, linestyle="--", color="gray", label="Same as 1 process alone")
plt.xticks(range(len(bar_procs)), [f"P = {p}" for p in bar_procs])
plt.title("Time per search, compared with one process alone")
plt.xlabel("Number of processes P")
plt.ylabel("Time per search (× one process)")
plt.ylim(0, 3.3)
plt.grid(True, axis="y", alpha=0.3)
plt.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "time_per_search.png"), dpi=200)
plt.close()
print("saved", os.path.join(out_dir, "time_per_search.png"))
