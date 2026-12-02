# DMK Solver: Transport-Based Network Design

Builds an efficient routing network from scratch using the **Dynamic Monge–Kantorovich (DMK)** optimal-transport model, and benchmarks it against classical shortest-path and Steiner tree routing.


## Idea

Most routing projects start from a fixed network and find shortest paths through it. This project instead *grows* the network: starting from an unconnected set of nodes with traffic sources and sinks, the DMK model repeatedly solves a sparse linear system so that edges carrying traffic are strengthened and unused edges fade away. What remains is a lean network shaped by where traffic actually needs to flow.

## How it works

1. **Solve the DMK dynamics:** at each timestep, solve a sparse linear system (SciPy) for the transport potential and update the edge conductivities.
2. **Prune adaptively:** remove weak edges using a threshold derived from each network's own edge-weight distribution, instead of a fixed cutoff. A fixed cutoff over- or under-prunes as network size and density change; the adaptive threshold cut the edge count by a further 23%.
3. **Benchmark:** compare against Dijkstra shortest-path and Steiner tree baselines over 30 randomised trials.

## Results

| Measure | Result |
|---|---|
| Edges used vs shortest-path baseline | 66% fewer |
| Terminals kept connected | 97% of trials |
| Runtime scaling | sub-linear up to 500 nodes |

## Files

| File | Purpose |
|---|---|
| `dmk_solver.py` | Core DMK solver (transport density, potential, sparse linear solve) |
| `dmk_router_fix.py` | Routing on the evolved network, with adaptive edge pruning |
| `steiner.py` | Steiner tree baseline |
| `comparitor.py` | Benchmark: DMK vs Dijkstra vs Steiner over repeated trials |
| `with_output.py` | Version that saves plots and results |

## Built with

Python · NumPy · SciPy (sparse solvers) · NetworkX · Matplotlib
