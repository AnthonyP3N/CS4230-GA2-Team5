# Parallel Closeness Centrality with MPI

CS 4230 Social Computing, Group Assignment 2. Team: Parth, Daniel, Anthony, Jomar.

## Files

    closeness_mpi.py            the program: mpi4py + Python standard library only (no NetworkX)
    run_experiments.py          runs the timing study (P = 1, 2, 4, 8, 16) and prints speedup, efficiency and cost
    make_plots.py               draws the graphs in our slides from results/results_final.csv
    results/results_final.csv   run 1: the measured timings shown in our slides
    results/results_run2.csv    run 2: the same study repeated, to check the results hold up
    Performance Results.xlsx    times, speedup, efficiency and cost for both datasets (formulas and charts)
    __pycache__/                compiled closeness_mpi.py

Put the SNAP files `facebook_combined.txt` and `twitter_combined.txt` (or the `.gz` versions) in this folder.

## Setup

Windows: Python 3.10 or newer, the Microsoft MPI runtime (`msmpisetup.exe`), then in a new terminal

    python -m pip install mpi4py matplotlib

macOS:

    python3 -m venv venv
    source venv/bin/activate
    python -m pip install mpi4py mpich matplotlib

## Run

    mpiexec -n 8 python closeness_mpi.py facebook_combined.txt
    mpiexec -n 8 python closeness_mpi.py twitter_combined.txt --directed
    mpiexec -n 1 python closeness_mpi.py facebook_combined.txt          # serial baseline, P = 1

Rank 0 writes every node's closeness to `output_facebook.txt` or `output_twitter.txt` (one
`node_id closeness` line per node) and prints the top 5 nodes, the average closeness, the
MPI.Wtime() time of each phase and the load balance.

## Performance study and graphs

    python run_experiments.py              # Facebook: P = 1, 2, 4, 8, 16, 3 runs each
    python run_experiments.py --twitter    # Facebook and Twitter (Twitter takes about 2 hours on 8 cores)
    python make_plots.py                   # graphs from results/results_final.csv into results/plots/

`run_experiments.py` adds every run to `results.csv` and `out/`, so start from an empty folder
for a fresh study. `python make_plots.py results.csv` draws the graphs from your own runs.

## Our two runs

Both runs used the same code, settings and PC (Ryzen 7 9700X, 8 cores / 16 threads):

- **Run 1** (December 6, early morning, PC otherwise idle): `results/results_final.csv`.
  Every number in our slides, spreadsheet and graphs comes from this run.
- **Run 2** (December 6, late morning to early afternoon): the full study repeated to check for any
  drop-off. Times were 3–10 % slower (the PC was in use during this run), but the scaling held:
  at P = 16 the speedup was 6.04× for Facebook (run 1: 6.02×) and 5.48× for Twitter (run 1: 5.74×).
  The closeness scores, top 5 and averages are the same.

`python make_plots.py results/results_run2.csv` draws run 2's graphs.

## Compile

    python -m compileall closeness_mpi.py

## Design

SPMD with mpi4py, following the lecture's source-partitioned formulation:
1. Rank 0 reads the edge list, skips self-loops and duplicates, maps ids to 0..n−1 and builds `neighbors[i]`.
2. `comm.bcast` gives every process the whole adjacency list.
3. Rank r runs BFS (collections.deque, distance list starting at −1) from sources r, r+P, r+2P, …
   with no communication. Closeness uses the reachable-component (Wasserman–Faust) form,
   which equals (n−1)/Σd when every node is reached.
4. `comm.gather` brings all (node, score) pairs to rank 0, which writes the output.

Time O(n(n+m)/P + (t_s + t_w(n+m)) log P + n t_w); space O(n+m) per process.