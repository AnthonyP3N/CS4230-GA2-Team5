"""
run_experiments.py - runs the whole performance study and prints the results table
CS 4230 Social Computing, Group Assignment 2
Works on Windows, macOS and Linux. Run it from the folder that holds the code and data.

    python run_experiments.py                  # Facebook: P = 1 (serial baseline), 2, 4, 8, 16, 3 runs each
    python run_experiments.py --twitter        # Facebook and Twitter (Twitter: about 2 hours on 8 cores)
    python run_experiments.py --procs 1 2 4 8 --reps 3
    python run_experiments.py --table          # only print the table from results.csv
    python run_experiments.py --affinity --csv results_pinned.csv
                                               # same study with each process pinned to its own core

MPI programs have to be started by mpiexec (that is what creates the P processes),
so this script calls mpiexec once per run. Every run appends one line to results.csv,
and its screen output is added to out/log_<dataset>.txt. Both files keep growing, so
delete them (or use --csv with a new name) before starting a fresh study.
"""
import argparse
import csv
import os
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict


def find_mpiexec():
    exe = shutil.which("mpiexec")
    # A virtual environment that is not activated: pip's mpich package puts mpiexec
    # in the same folder as python (venv/bin on macOS and Linux).
    here = os.path.dirname(sys.executable)
    for name in ("mpiexec", "mpiexec.exe"):
        if exe is None and os.path.exists(os.path.join(here, name)):
            exe = os.path.join(here, name)
    win_default = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
    if exe is None and os.path.exists(win_default):
        exe = win_default
    if exe is None:
        sys.exit("mpiexec not found. Windows: install Microsoft MPI. "
                 "macOS or Linux: run  python -m pip install mpich  (in your virtual environment).")
    return exe


def mpi_flags(mpiexec, affinity):
    """mpiexec options that depend on the operating system and the MPI library."""
    version = ""
    if os.name != "nt":                       # Microsoft MPI has no --version option
        try:
            version = subprocess.run([mpiexec, "--version"], capture_output=True,
                                     text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            pass
    open_mpi = "Open MPI" in version or "OpenRTE" in version
    flags = []
    if open_mpi:
        # Open MPI (for example from Homebrew) refuses to start more processes than
        # cores, e.g. P = 16 on an 8-core Mac, unless it is told to oversubscribe.
        flags.append("--oversubscribe")
    if affinity:
        if os.name == "nt":
            flags += ["-affinity", "-affinity_layout", "spread:P"]    # Microsoft MPI
        elif sys.platform == "darwin":
            print("Note: macOS does not let programs pin processes to cores, so --affinity is ignored.")
        elif open_mpi:
            flags += ["--bind-to", "core"]
        else:
            flags += ["-bind-to", "core"]                             # MPICH
    return flags


def run(cmd, log):
    """Run one command, show its output live and copy it to the log file."""
    print(">>", " ".join(os.path.basename(c) if i < 2 else c for i, c in enumerate(cmd)), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log, "a") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            print(line, end="")
            f.write(line)
        if proc.wait() != 0:
            sys.exit(f"Run failed (exit code {proc.returncode}). See the messages above.")


def study(name, directed, procs, reps, data, mpiexec, csv_path, pin_args):
    path = os.path.join(data, f"{name}_combined.txt")
    if not os.path.exists(path):
        path += ".gz"
    if not os.path.exists(path):
        print(f"Missing {name}_combined.txt in {data}, skipping {name}.")
        return
    flags = ["--directed"] if directed else []
    log = os.path.join("out", f"log_{name}.txt")
    py = sys.executable                       # the same Python that runs this script
    for p in procs:                           # P = 1 is the serial baseline T(1)
        for r in range(1, reps + 1):
            print(f"\n=== {name}: P = {p}, run {r} ===")
            run([mpiexec, "-n", str(p), *pin_args, py, "closeness_mpi.py", path, *flags, "--csv", csv_path,
                 "--run", str(r), "--output", os.path.join("out", f"output_{name}_P{p}.txt")], log)


def table(csv_path="results.csv"):
    """Median time per (dataset, P), with speedup, efficiency and cost."""
    if not os.path.exists(csv_path):
        print("No results.csv yet.")
        return
    times = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            times[(row["dataset"], int(row["P"]))].append(float(row["total"]))
    for ds in sorted({d for d, _ in times if not d.endswith("-serial")}):
        serial = times.get((ds + "-serial", 1)) or times.get((ds, 1))   # serial program, else P = 1
        if not serial:
            print(f"\n{ds}: no P = 1 runs yet, so no speedup")
            continue
        t1 = statistics.median(serial)
        print(f"\n{ds}: T(1) = {t1:.3f} s (median of {len(serial)} single-process runs)")
        print(f"{'P':>4} {'runs':>5} {'T(P) s':>10} {'speedup':>8} {'effic.':>7} {'cost P*T(P)':>12}")
        for (d, p) in sorted(k for k in times if k[0] == ds):
            tp = statistics.median(times[(d, p)])
            s = t1 / tp
            print(f"{p:>4} {len(times[(d, p)]):>5} {tp:>10.3f} {s:>8.2f} {s / p:>7.2f} {p * tp:>12.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", help="folder with the *_combined.txt files")
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--reps", type=int, default=3, help="repetitions for Facebook")
    ap.add_argument("--twitter", action="store_true", help="also run Twitter")
    ap.add_argument("--twitter-reps", type=int, default=1)
    ap.add_argument("--table", action="store_true", help="only print the table from the CSV file")
    ap.add_argument("--csv", default="results.csv", help="CSV file for the timings (default results.csv)")
    ap.add_argument("--datasets", nargs="+", choices=["facebook", "twitter"], default=["facebook"])
    ap.add_argument("--affinity", action="store_true",
                    help="pin each process to its own physical core (Windows: Microsoft MPI "
                         "-affinity spread:P; Linux: -bind-to core; not possible on macOS)")
    args = ap.parse_args()

    if not args.table:
        mpiexec = find_mpiexec()
        os.makedirs("out", exist_ok=True)
        pin_args = mpi_flags(mpiexec, args.affinity)
        datasets = list(args.datasets)
        if args.twitter and "twitter" not in datasets:
            datasets.append("twitter")
        if "facebook" in datasets:
            study("facebook", False, args.procs, args.reps, args.data, mpiexec, args.csv, pin_args)
        if "twitter" in datasets:
            study("twitter", True, args.procs, args.twitter_reps, args.data, mpiexec, args.csv, pin_args)
    table(args.csv)


if __name__ == "__main__":
    main()
