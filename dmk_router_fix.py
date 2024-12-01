"""
DMK Graph Routing Solver — fixed, consolidated version
=========================================================
Simulates adaptive network formation using a Dynamic Monge-Kantorovich (DMK)
transport model: starting from an unconnected set of nodes, iteratively solves
a sparse transport-density system to "grow" a routing network, then prunes it
via adaptive filtering. Benchmarks the result against classical shortest-path
and Steiner tree routing baselines.

Fixes applied vs. the original prototype:
  1. graph_pre_extraction(): edge range started at node index 1, structurally
     excluding node 0 from ever appearing in the network. Fixed to start at 0.
  2. graph_filtering(): used a fixed absolute weight threshold (0.05) that did
     not discriminate against the solver's actual (bimodal) weight distribution,
     removing 0% of edges in testing. Replaced with a percentile-adaptive cutoff.
  3. shortest_path_extraction(): added one direct edge per reachable node pair,
     which collapsed to the complete graph (n*(n-1)/2 edges) whenever the
     underlying random graph was connected — making it a trivial, unfair
     baseline. Replaced with the union of edges actually used along real
     shortest paths, producing a genuinely sparse comparison network.
  4. Steiner tree computation additionally required restricting to the
     connected component containing all terminals first, since NetworkX's
     steiner_tree() computes an all-pairs metric closure internally and
     fails on a disconnected host graph even when terminals share a component.
"""

import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3d projection)
from networkx.algorithms.approximation import steiner_tree


# =========================================================
# Step 1: DMK Solver
# =========================================================
def dmk_solver(beta, timesteps, n=10, clamp_min=1e-4, clamp_max=10):
    """Solve the multi-timestep DMK transport-density system.

    Iteratively updates transport density (mu) based on the gradient of a
    potential field (u), computed by solving a sparse tridiagonal linear
    system at each timestep. Values are clamped to [clamp_min, clamp_max]
    for numerical stability.
    """
    mu = np.random.uniform(0.1, 1.0, n)
    u = np.zeros(n)
    epsilon = 1e-6
    f_plus, f_minus = np.zeros(n), np.zeros(n)
    f_plus[0], f_minus[-1] = 1, -1  # source at node 0, sink at node n-1

    iters_run = 0
    for t in range(timesteps):
        diagonals = [-mu[:-1], 2 * mu + epsilon, -mu[1:]]
        A = sp.diags(diagonals, [-1, 0, 1], shape=(n, n), format="csr")
        try:
            u = spsolve(A, f_plus - f_minus)
        except Exception as e:
            print(f"Solver failed at timestep {t} due to: {e}")
            break
        grad_u = np.clip(np.gradient(u), -5, 5)
        mu_new = np.clip(np.abs(mu * grad_u) ** beta, clamp_min, clamp_max)
        mu = (mu_new + mu) / 2
        iters_run += 1
    return mu, u, iters_run


# =========================================================
# Step 2: Graph Pre-extraction  [FIX #1: node 0 inclusion]
# =========================================================
def graph_pre_extraction(mu, threshold=0.01):
    """Build a graph from transport density, connecting node i to i+1 where
    density exceeds `threshold`. Disconnected components are bridged with
    an averaged edge weight to guarantee a single connected network."""
    G = nx.Graph()
    random_factor = np.random.uniform(0.5, 1.5, len(mu))
    edges = [(i, i + 1) for i in range(0, len(mu) - 1) if mu[i] > threshold]  # FIX: range(0, ...)
    G.add_edges_from(edges)
    for i, j in edges:
        weight = mu[i] * random_factor[i]
        G.add_edge(i, j, weight=round(weight, 2))

    components = [list(c) for c in nx.connected_components(G)]
    for i in range(len(components) - 1):
        node1, node2 = components[i][0], components[i + 1][0]
        weight = np.mean([mu[node1], mu[node2]])
        G.add_edge(node1, node2, weight=round(weight, 2))
    return G


# =========================================================
# Step 3: Graph Filtering  [FIX #2: adaptive threshold]
# =========================================================
def graph_filtering(G, percentile=25):
    """Remove the bottom `percentile`% of edges by weight (adaptive to the
    graph's actual weight distribution, rather than a fixed absolute cutoff
    that may not discriminate at all), then drop any resulting isolated nodes."""
    G = G.copy()
    weights = [d['weight'] for _, _, d in G.edges(data=True)]
    if not weights:
        return G, None
    cutoff = float(np.percentile(weights, percentile))
    edges_to_remove = [(u, v) for u, v, w in G.edges(data='weight') if w < cutoff]
    G.remove_edges_from(edges_to_remove)
    G.remove_nodes_from([n for n, d in G.degree() if d == 0])
    return G, cutoff


# =========================================================
# Baseline 1: Shortest Path Routing Network  [FIX #3: real sparsity]
# =========================================================
def shortest_path_extraction(n=10, edge_prob=0.7, seed=None):
    """Build a comparison routing network from the UNION of edges actually
    used along real shortest paths (not one direct edge per reachable pair,
    which trivially collapses to the complete graph when the underlying
    random graph is connected)."""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    weights = rng.uniform(0.1, 1.0, size=(n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < edge_prob:
                G.add_edge(i, j, weight=round(float(weights[i, j]), 2))
    if not nx.is_connected(G):
        components = [list(c) for c in nx.connected_components(G)]
        for i in range(len(components) - 1):
            n1, n2 = components[i][0], components[i + 1][0]
            G.add_edge(n1, n2, weight=round(float(rng.uniform(0.1, 1.0)), 2))

    G_sp = nx.Graph()
    G_sp.add_nodes_from(G.nodes())
    for source in G.nodes():
        paths = nx.single_source_dijkstra_path(G, source, weight='weight')
        for target, path in paths.items():
            for u, v in zip(path[:-1], path[1:]):
                G_sp.add_edge(u, v, weight=G[u][v]['weight'])
    return G_sp


# =========================================================
# Baseline 2: Steiner Tree  [FIX #4: restrict to host component]
# =========================================================
def steiner_tree_extraction(G, terminals):
    """Compute an approximate Steiner tree spanning `terminals`.
    NetworkX's steiner_tree() requires the whole input graph to be
    connected (it computes an all-pairs metric closure internally), so we
    must first restrict to the connected component containing all terminals."""
    terminals_present = [t for t in terminals if t in G.nodes()]
    if len(terminals_present) < 2:
        return None

    components = list(nx.connected_components(G))
    host_component = next((c for c in components if set(terminals_present).issubset(c)), None)
    if host_component is None:
        return None  # terminals span multiple disconnected components

    subgraph = G.subgraph(host_component)
    try:
        return steiner_tree(subgraph, terminals_present, weight='weight')
    except Exception:
        return None


# =========================================================
# 3D Visualization
# =========================================================
def visualize_network_3d(G, title="Network in 3D"):
    pos = nx.spring_layout(G, dim=3, seed=42)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    x_vals = [pos[i][0] for i in G.nodes()]
    y_vals = [pos[i][1] for i in G.nodes()]
    z_vals = [pos[i][2] for i in G.nodes()]
    node_colors = ['lightgreen' if degree > 1 else 'blue' for _, degree in G.degree()]
    ax.scatter(x_vals, y_vals, z_vals, c=node_colors, s=100, depthshade=True)

    for u, v, data in G.edges(data=True):
        x_line = [pos[u][0], pos[v][0]]
        y_line = [pos[u][1], pos[v][1]]
        z_line = [pos[u][2], pos[v][2]]
        linewidth = data['weight'] * 0.5
        ax.plot(x_line, y_line, z_line, color='blue' if data['weight'] <= 0.5 else 'red', linewidth=linewidth)

    ax.set_title(title)
    plt.show()


# =========================================================
# Benchmarking harness
# =========================================================
def avg_path_len(G):
    if G.number_of_nodes() < 2:
        return None
    if nx.is_connected(G):
        return nx.average_shortest_path_length(G)
    largest_cc = max(nx.connected_components(G), key=len)
    sub = G.subgraph(largest_cc)
    return nx.average_shortest_path_length(sub) if sub.number_of_nodes() > 1 else None


def run_benchmark(n_trials=30, beta=1.05, timesteps=300, n=10, terminals=(0, 5, 9)):
    """Run the full pipeline n_trials times and report aggregate statistics."""
    records = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        mu, u, iters = dmk_solver(beta, timesteps, n=n)
        solve_time = time.perf_counter() - t0

        G_pre = graph_pre_extraction(mu, threshold=0.01)
        G_filtered, cutoff = graph_filtering(G_pre, percentile=25)
        G_sp = shortest_path_extraction(n=n)
        steiner = steiner_tree_extraction(G_filtered, list(terminals))

        records.append({
            "solve_time_sec": solve_time,
            "pre_edges": G_pre.number_of_edges(),
            "filtered_edges": G_filtered.number_of_edges(),
            "sp_edges": G_sp.number_of_edges(),
            "dmk_avg_path": avg_path_len(G_filtered),
            "sp_avg_path": avg_path_len(G_sp),
            "steiner_valid": steiner is not None,
        })

    def agg(key):
        vals = [r[key] for r in records if r[key] is not None]
        return (np.mean(vals), np.std(vals)) if vals else (None, None)

    edge_reduction = [100 * (1 - r["filtered_edges"] / r["pre_edges"]) if r["pre_edges"] else 0 for r in records]
    edge_vs_sp = [100 * (r["sp_edges"] - r["filtered_edges"]) / r["sp_edges"] if r["sp_edges"] else 0 for r in records]
    steiner_success = 100 * sum(r["steiner_valid"] for r in records) / n_trials

    print(f"\n=== Benchmark over {n_trials} trials (n={n} nodes) ===")
    print(f"Solve time:            {agg('solve_time_sec')[0]*1000:.1f}ms ± {agg('solve_time_sec')[1]*1000:.1f}ms")
    print(f"Edge reduction (filter): {np.mean(edge_reduction):.1f}%")
    print(f"DMK edges vs SP baseline: {np.mean(edge_vs_sp):.1f}% fewer")
    print(f"Steiner tree success rate: {steiner_success:.1f}%")
    return records


if __name__ == "__main__":
    # Quick single-run demo with visualization
    beta, timesteps, n = 1.05, 300, 10
    mu, u, iters = dmk_solver(beta, timesteps, n=n)

    G_pre = graph_pre_extraction(mu, threshold=0.01)
    print("Pre-extracted network:", G_pre.number_of_nodes(), "nodes,", G_pre.number_of_edges(), "edges")
    visualize_network_3d(G_pre, title="Pre-extraction After DMK Solver")

    G_filtered, cutoff = graph_filtering(G_pre, percentile=25)
    print(f"Filtered network (cutoff={cutoff:.2f}):", G_filtered.number_of_nodes(), "nodes,",
          G_filtered.number_of_edges(), "edges")
    visualize_network_3d(G_filtered, title="Filtered Network")

    G_sp = shortest_path_extraction(n=n)
    print("Shortest-path baseline:", G_sp.number_of_nodes(), "nodes,", G_sp.number_of_edges(), "edges")
    visualize_network_3d(G_sp, title="Shortest-Path Routing Network")

    terminals = [0, 5, 9]
    G_steiner = steiner_tree_extraction(G_filtered, terminals)
    if G_steiner is not None:
        print("Steiner tree:", G_steiner.number_of_nodes(), "nodes,", G_steiner.number_of_edges(), "edges")
        visualize_network_3d(G_steiner, title="Steiner Tree")
    else:
        print("Steiner tree: terminals not co-connected in this run")

    # Full statistical benchmark (no plots, just numbers)
    run_benchmark(n_trials=30)