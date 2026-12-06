"""
closeness_mpi.py
CS 4230 Social Computing - Group Assignment 2: Parallel Closeness Centrality with MPI
Team: Parth, Daniel, Anthony, Jomar

Computes the closeness centrality of every node of a SNAP graph with a
source-partitioned parallel breadth-first search, written with mpi4py.

How to run (SPMD: mpiexec starts P copies of this same script, ranks 0 .. P-1):
    mpiexec -n 8 python closeness_mpi.py facebook_combined.txt
    mpiexec -n 8 python closeness_mpi.py twitter_combined.txt --directed
    mpiexec -n 1 python closeness_mpi.py facebook_combined.txt      (P = 1: serial baseline)

Rank 0 writes every node's closeness to output_facebook.txt or output_twitter.txt
(named after the input file) and prints the top 5 nodes,
the average closeness and the MPI.Wtime() timing of each phase.
No NetworkX or other graph library is used: only mpi4py and the standard library.
"""
import argparse
import gzip
import os
from collections import deque

from mpi4py import MPI

# Published SNAP statistics, used to check that the graph was read correctly.
# (SNAP's Twitter edge count includes 14 self-loops, which we skip.)
SNAP_COUNTS = {"facebook": (4039, 88234), "twitter": (81306, 1768149)}


def load_graph(path, directed):
    """Rank 0 only: read a SNAP edge list ("u v" on each line) into an adjacency list.

    - self-loops (u == v) are skipped, since they never shorten a path
    - duplicate edges are skipped (the combined files list some edges more than once)
    - SNAP node ids are mapped to 0 .. n-1 so they can index Python lists

    Returns (neighbors, node_ids, edge_count, self_loop_count), where neighbors[i]
    is the list of nodes that node i links to and node_ids[i] is its SNAP id.
    """
    opener = gzip.open if path.endswith(".gz") else open
    edges = set()
    self_loops = set()
    with opener(path, "rt") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or line.startswith("#"):
                continue
            u = int(parts[0])
            v = int(parts[1])
            if u == v:
                self_loops.add(u)
                continue
            if not directed and u > v:
                u, v = v, u              # undirected: store each edge once, as (smaller, larger)
            edges.add((u, v))

    # Map SNAP ids to 0 .. n-1 in sorted order, so the output file lists nodes by id.
    all_ids = set()
    for u, v in edges:
        all_ids.add(u)
        all_ids.add(v)
    node_ids = sorted(all_ids)
    index_of = {}
    for index, node in enumerate(node_ids):
        index_of[node] = index

    n = len(node_ids)
    neighbors = []
    for i in range(n):
        neighbors.append([])
    for u, v in edges:
        a = index_of[u]
        b = index_of[v]
        neighbors[a].append(b)          # directed (Twitter): u follows v, so u -> v
        if not directed:
            neighbors[b].append(a)      # undirected (Facebook): the edge works both ways
    for neighbor_list in neighbors:
        neighbor_list.sort()
    return neighbors, node_ids, len(edges), len(self_loops)


def bfs_from_source(source, neighbors, n):
    """Single-source shortest paths by breadth-first search.

    Both graphs are unweighted (every edge has length 1), so BFS reaches nodes in
    order of distance and gives the same distances as Dijkstra, using a plain FIFO
    queue instead of a priority queue. Cost: O(n + m) per source.

    Returns (total_distance, reached): the sum of the distances from source to every
    node it can reach, and the number of nodes reached (counting source itself).
    """
    distance = [-1] * n                  # -1 means "not visited yet"
    distance[source] = 0
    queue = deque([source])
    total_distance = 0
    reached = 1                          # the source reaches itself
    while queue:
        u = queue.popleft()              # oldest node first, so nodes leave in distance order
        next_distance = distance[u] + 1
        for v in neighbors[u]:
            if distance[v] == -1:        # first time we see v: this is its shortest distance
                distance[v] = next_distance
                total_distance += next_distance
                reached += 1
                queue.append(v)
    return total_distance, reached


def compute_closeness(total_distance, reached, n):
    """Closeness centrality of one node.

    Assignment definition: C(v) = 1 / average distance = (n - 1) / sum of distances.
    That needs every node to be reachable, which holds for Facebook but not for the
    directed Twitter graph (some distances are infinite). As in our proposal we use
    the reachable-component (Wasserman-Faust) form: the average over the nodes that
    are reached, scaled by the fraction of nodes reached. When every node is reached
    (reached = n) it is exactly the assignment formula.
    """
    if reached <= 1:
        return 0.0                       # the node reaches no other node
    fraction_reached = (reached - 1) / (n - 1)
    average_distance = total_distance / (reached - 1)
    return fraction_reached / average_distance


def main():
    parser = argparse.ArgumentParser(description="Parallel closeness centrality with mpi4py")
    parser.add_argument("edge_file", help="SNAP edge list, .txt or .txt.gz")
    parser.add_argument("--directed", action="store_true", help="use for Twitter (follower -> followed)")
    parser.add_argument("--output", default=None, help="default: output_<dataset>.txt")
    parser.add_argument("--csv", default=None, help="append this run's timings to a CSV file")
    parser.add_argument("--run", type=int, default=1, help="repetition number written to the CSV")
    args = parser.parse_args()

    # Dataset name from the file name (facebook_combined.txt -> facebook), so each
    # dataset gets its own output file and one run never overwrites the other.
    dataset = os.path.basename(args.edge_file).split("_")[0].split(".")[0]
    if args.output is None:
        args.output = f"output_{dataset}.txt"

    # SPMD model: every process runs this same script; the rank tells each copy who it is.
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()               # P, the number of processes

    # A Barrier before each timestamp makes all ranks start the phase together,
    # so MPI.Wtime() differences measure the slowest rank, i.e. the parallel time.
    comm.Barrier()
    t_start = MPI.Wtime()

    # ---------- Phase 1: rank 0 reads the graph ----------
    if rank == 0:
        neighbors, node_ids, edge_count, self_loops = load_graph(args.edge_file, args.directed)
        n = len(node_ids)
        print(f"Loaded {args.edge_file}: n = {n}, edges = {edge_count}, P = {size}", flush=True)
        for name, (snap_nodes, snap_edges) in SNAP_COUNTS.items():
            if name in os.path.basename(args.edge_file).lower():
                ok = (n == snap_nodes and edge_count + self_loops == snap_edges)
                print(f"SNAP check: {n} nodes (SNAP {snap_nodes}), {edge_count} edges + "
                      f"{self_loops} self-loops (SNAP {snap_edges}) -> {'OK' if ok else 'MISMATCH'}",
                      flush=True)
    else:
        neighbors = None
    comm.Barrier()
    t_loaded = MPI.Wtime()

    # ---------- Phase 2: one-to-all broadcast of the graph ----------
    # Source-partitioned formulation (lecture): the graph is replicated on every
    # process, so no messages are needed while the shortest paths are computed.
    # This is the only time the graph is sent: about (ts + tw * (n + m)) * log P.
    neighbors = comm.bcast(neighbors, root=0)
    n = len(neighbors)
    comm.Barrier()
    t_broadcast = MPI.Wtime()

    # Give every rank the same memory layout of the graph. The broadcast copy
    # (unpickled on ranks 1 .. P-1) has a separate Python int object for every edge
    # entry, while rank 0's lists share one int object per node. In our tests BFS ran
    # about 20% slower on the unpickled layout, which made the ranks uneven. So every
    # rank points its lists at one shared int object per node: O(n + m) work.
    node_number = list(range(n))
    for i in range(n):
        relinked = []
        for v in neighbors[i]:
            relinked.append(node_number[v])
        neighbors[i] = relinked
    comm.Barrier()
    t_setup = MPI.Wtime()

    # ---------- Phase 3: each rank runs BFS from its own sources (no communication) ----------
    # Cyclic ("card dealing") assignment: rank r takes sources r, r + P, r + 2P, ...
    # Every rank gets about n / P sources and a mix of slow and fast searches, which
    # balances the load better than giving each rank a block of consecutive nodes.
    my_results = []
    compute_start = MPI.Wtime()
    for source in range(rank, n, size):
        total_distance, reached = bfs_from_source(source, neighbors, n)
        my_results.append((source, compute_closeness(total_distance, reached, n)))
    my_compute_time = MPI.Wtime() - compute_start
    comm.Barrier()
    t_computed = MPI.Wtime()

    # ---------- Phase 4: all-to-one gather of the results on rank 0 ----------
    # Each rank sends its (source, closeness) pairs once; n values in total.
    gathered = comm.gather(my_results, root=0)
    compute_times = comm.gather(my_compute_time, root=0)     # for the load-balance check
    t_gathered = MPI.Wtime()

    if rank == 0:
        closeness = [0.0] * n
        for rank_results in gathered:
            for source, score in rank_results:
                closeness[source] = score

        with open(args.output, "w") as f:
            f.write("# node_id closeness_centrality\n")
            for i in range(n):
                f.write(f"{node_ids[i]} {closeness[i]:.10f}\n")
        t_written = MPI.Wtime()

        print("Top 5 nodes by closeness centrality:")
        ranking = sorted(range(n), key=lambda i: closeness[i], reverse=True)
        for place in range(min(5, n)):
            i = ranking[place]
            print(f"  {place + 1}. node {node_ids[i]}  closeness = {closeness[i]:.6f}")
        print(f"Average closeness over all {n} nodes = {sum(closeness) / n:.6f}")

        timing = {
            "load": t_loaded - t_start,
            "broadcast": t_broadcast - t_loaded,
            "setup": t_setup - t_broadcast,
            "compute": t_computed - t_setup,
            "gather": t_gathered - t_computed,
            "write": t_written - t_gathered,
        }
        total_time = t_written - t_start
        print("Timing (seconds): " + ", ".join(f"{phase} {secs:.3f}" for phase, secs in timing.items())
              + f", TOTAL {total_time:.3f}")
        fastest, slowest = min(compute_times), max(compute_times)
        print(f"Load balance: fastest rank {fastest:.3f}s, slowest rank {slowest:.3f}s, "
              f"slowest/fastest = {slowest / fastest:.3f}")
        print(f"All {n} scores written to {args.output}")

        if args.csv:
            new_file = not os.path.exists(args.csv)
            with open(args.csv, "a") as f:
                if new_file:
                    f.write("dataset,P,run,n,edges,load,broadcast,setup,compute,"
                            "gather,write,total,compute_min,compute_max\n")
                f.write(f"{dataset},{size},{args.run},{n},{edge_count},{timing['load']:.6f},"
                        f"{timing['broadcast']:.6f},{timing['setup']:.6f},{timing['compute']:.6f},{timing['gather']:.6f},"
                        f"{timing['write']:.6f},{total_time:.6f},{fastest:.6f},{slowest:.6f}\n")


if __name__ == "__main__":
    main()
