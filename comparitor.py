import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms.approximation import steiner_tree  # For Steiner Tree

# Step 1: Solve the DMK Equations
def dmk_solver(beta, timesteps, n=10, clamp_min=1e-4, clamp_max=10):
    x = np.linspace(0, 1, n)
    mu = np.random.uniform(0.1, 1.0, n)  # Random transport density values
    u = np.zeros(n)
    epsilon = 1e-6
    mu_min = clamp_min
    mu_max = clamp_max
    f_plus = np.zeros(n)
    f_minus = np.zeros(n)
    f_plus[0], f_minus[-1] = 1, -1

    for t in range(timesteps):
        diagonals = [-mu[:-1], 2 * mu + epsilon, -mu[1:]]
        A = sp.diags(diagonals, [-1, 0, 1], shape=(n, n), format="csr")
        try:
            u = spsolve(A, f_plus - f_minus)
        except Exception as e:
            print(f"Solver failed at timestep {t} due to: {e}")
            break
        grad_u = np.gradient(u)
        grad_u = np.clip(grad_u, -5, 5)
        mu_new = np.abs(mu * grad_u) ** beta
        mu_new = np.clip(mu_new, mu_min, mu_max)
        mu = (mu_new + mu) / 2
    return mu, u

# Step 2: Graph Pre-extraction
def graph_pre_extraction(mu, threshold=0.01):
    G = nx.Graph()
    random_factor = np.random.uniform(0.5, 1.5, len(mu))
    edges = [(i, i + 1) for i in range(1, len(mu) - 1) if mu[i] > threshold]
    G.add_edges_from(edges)
    for i, j in edges:
        weight = mu[i] * random_factor[i]
        G.add_edge(i, j, weight=round(weight, 2))
    components = list(nx.connected_components(G))
    components = [list(component) for component in components]
    for i in range(len(components) - 1):
        node1 = components[i][0]
        node2 = components[i + 1][0]
        weight = np.mean([mu[node1], mu[node2]])
        G.add_edge(node1, node2, weight=round(weight, 2))
    return G

# Step 3: Graph Filtering
def graph_filtering(G, min_weight=0.05):
    edges_to_remove = [(u, v) for u, v, w in G.edges(data='weight') if w < min_weight]
    G.remove_edges_from(edges_to_remove)
    nodes_to_remove = [node for node, degree in G.degree() if degree == 0]
    G.remove_nodes_from(nodes_to_remove)
    return G

# Steiner Tree Extraction Method
def steiner_tree_extraction(G, terminals):
    # Ensure that all terminal nodes exist in the graph
    terminals = [node for node in terminals if node in G.nodes()]
    if len(terminals) < 2:
        raise ValueError("Not enough terminals for Steiner Tree extraction.")
    return steiner_tree(G, terminals, weight='weight')

# Shortest Path Extraction
def shortest_path_extraction(n=10):
    G = nx.Graph()
    weights = np.random.uniform(0.1, 1.0, size=(n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.random.random() > 0.3:
                G.add_edge(i, j, weight=round(weights[i, j], 2))
    paths = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))
    G_shortest_paths = nx.Graph()
    for source, target_lengths in paths.items():
        for target, length in target_lengths.items():
            if source != target:
                G_shortest_paths.add_edge(source, target, weight=round(length, 2))
    return G_shortest_paths

# 3D Visualization for Network Comparison
def visualize_network_3d_comparison(G, title="Network in 3D"):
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
# Comparison of Efficiency and Metrics (Line and Bar Graph Version)
def compare_efficiency_graphs(G_dmk, G_shortest_paths, G_steiner):
    dmk_throughput = np.mean([data['weight'] for u, v, data in G_dmk.edges(data=True)])
    sp_throughput = np.mean([data['weight'] for u, v, data in G_shortest_paths.edges(data=True)])
    steiner_throughput = np.mean([data['weight'] for u, v, data in G_steiner.edges(data=True)])

    # Network size (number of nodes and edges)
    dmk_size = (G_dmk.number_of_nodes(), G_dmk.number_of_edges())
    sp_size = (G_shortest_paths.number_of_nodes(), G_shortest_paths.number_of_edges())
    steiner_size = (G_steiner.number_of_nodes(), G_steiner.number_of_edges())

    # Routing capability
    dmk_routing_eff = nx.average_shortest_path_length(G_dmk) if nx.is_connected(G_dmk) else float('inf')
    sp_routing_eff = nx.average_shortest_path_length(G_shortest_paths) if nx.is_connected(G_shortest_paths) else float('inf')
    steiner_routing_eff = nx.average_shortest_path_length(G_steiner) if nx.is_connected(G_steiner) else float('inf')

    # Data for plotting line and bar graphs
    metrics = ['Throughput', 'Node Count', 'Edge Count', 'Routing Efficiency']
    dmk_values = [dmk_throughput, dmk_size[0], dmk_size[1], dmk_routing_eff]
    sp_values = [sp_throughput, sp_size[0], sp_size[1], sp_routing_eff]
    steiner_values = [steiner_throughput, steiner_size[0], steiner_size[1], steiner_routing_eff]

    # Create line plots for each metric
    plt.figure(figsize=(12, 8))

    # Line graph
    plt.subplot(2, 1, 1)
    x = np.arange(len(metrics))

    plt.plot(x, dmk_values, marker='o', label='DMK Solver', color='blue')
    plt.plot(x, sp_values, marker='o', label='Shortest Path', color='green')
    plt.plot(x, steiner_values, marker='o', label='Steiner Tree', color='orange')

    plt.xlabel('Metrics')
    plt.ylabel('Values')
    plt.title('Line Graph Comparison: DMK Solver, Shortest Path, and Steiner Tree')
    plt.xticks(x, metrics)
    plt.legend()
    plt.grid(True)

    # Bar graph
    plt.subplot(2, 1, 2)
    bar_width = 0.25
    x = np.arange(len(metrics))

    plt.bar(x - bar_width, dmk_values, width=bar_width, label='DMK Solver', color='blue')
    plt.bar(x, sp_values, width=bar_width, label='Shortest Path', color='green')
    plt.bar(x + bar_width, steiner_values, width=bar_width, label='Steiner Tree', color='orange')

    plt.xlabel('Metrics')
    plt.ylabel('Values')
    plt.title('Bar Graph Comparison: DMK Solver, Shortest Path, and Steiner Tree')
    plt.xticks(x, metrics)
    plt.legend()
    plt.grid(axis='y')

    plt.tight_layout()
    plt.show()

# Main Function to Run All Methods and Compare
def main():
    # Solve using DMK Solver
    beta = 1.05
    timesteps = 300
    mu, u = dmk_solver(beta, timesteps, n=10)  # Small number of nodes (10)

    # Pre-extract the graph using DMK
    G_dmk = graph_pre_extraction(mu, threshold=0.01)
    print("Displaying the network after pre-extraction (DMK solver):")
    visualize_network_3d_comparison(G_dmk, title="Pre-extraction After DMK Solver in 3D")

    # Filter the graph (DMK)
    G_filtered_dmk = graph_filtering(G_dmk)

    # Extract the shortest paths
    G_shortest_paths = shortest_path_extraction(n=10)
    print("Displaying the network of shortest paths:")
    visualize_network_3d_comparison(G_shortest_paths, title="Shortest Path Network in 3D")

    # Extract the Steiner tree
    terminals = [0, 5, 9]  # Some chosen terminals
    G_steiner = steiner_tree_extraction(G_filtered_dmk, terminals)
    print("Displaying the Steiner tree extracted network:")
    visualize_network_3d_comparison(G_steiner, title="Steiner Tree Network in 3D")

    # Compare efficiency metrics using line and bar graphs
    compare_efficiency_graphs(G_filtered_dmk, G_shortest_paths, G_steiner)

if __name__ == '__main__':
    main()