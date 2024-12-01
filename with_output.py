import numpy as np
import scipy.sparse as sp  # Import for sparse matrix handling
from scipy.sparse.linalg import spsolve  # Solver for sparse matrices
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Step 1: Solve the DMK Equations with Small Number of Nodes
def dmk_solver(beta, timesteps, n=10, clamp_min=1e-4, clamp_max=10):
    x = np.linspace(0, 1, n)
    dx = x[1] - x[0]

    # Initialize transport density and potential
    mu = np.random.uniform(0.1, 1.0, n)  # Small random values for transport density
    u = np.zeros(n)  # Potential

    epsilon = 1e-6  # Stabilization term
    mu_min = clamp_min  # Lower bound for mu to prevent underflow
    mu_max = clamp_max  # Upper bound to avoid overflow

    # Source and sink
    f_plus = np.zeros(n)
    f_minus = np.zeros(n)
    f_plus[0], f_minus[-1] = 1, -1  # Sources and sinks at the ends

    for t in range(timesteps):
        # Diagonal matrix representing the system
        diagonals = [-mu[:-1], 2 * mu + epsilon, -mu[1:]]
        A = sp.diags(diagonals, [-1, 0, 1], shape=(n, n), format="csr")

        # Solve for the potential u
        try:
            u = spsolve(A, f_plus - f_minus)
        except Exception as e:
            print(f"Solver failed at timestep {t} due to: {e}")
            break

        # Update the transport density (mu) with stabilized gradient
        grad_u = np.gradient(u)
        grad_u = np.clip(grad_u, -5, 5)  # Clamping the gradient

        mu_new = np.abs(mu * grad_u) ** beta
        mu_new = np.clip(mu_new, mu_min, mu_max)

        mu = (mu_new + mu) / 2  # Damped update for stability

    return mu, u

# Step 2: Pre-extract the Graph (Network Extraction with Small Node Set)
def graph_pre_extraction(mu, threshold=0.01):
    G = nx.Graph()

    # Define edges based on thresholded transport density
    random_factor = np.random.uniform(0.5, 1.5, len(mu))  # Random multiplier between 0.5 and 1.5
    edges = [(i, i + 1) for i in range(1, len(mu) - 1) if mu[i] > threshold]
    G.add_edges_from(edges)

    # Add edge weights based on the transport density
    for i, j in edges:
        weight = mu[i] * random_factor[i]  # Randomize edge weights
        G.add_edge(i, j, weight=round(weight, 2))  # Round weights to 2 decimal places

    # Ensure a connected graph by connecting disconnected components
    components = list(nx.connected_components(G))
    components = [list(component) for component in components]
    for i in range(len(components) - 1):
        node1 = components[i][0]
        node2 = components[i + 1][0]
        weight = np.mean([mu[node1], mu[node2]])  # Average weight
        G.add_edge(node1, node2, weight=round(weight, 2))  # Round weights to 2 decimal places

    return G

# Step 3: Graph Filtering to Remove Redundant Nodes/Edges
def graph_filtering(G, min_weight=0.05):
    # Remove edges with weights below a minimum value
    edges_to_remove = [(u, v) for u, v, w in G.edges(data='weight') if w < min_weight]
    G.remove_edges_from(edges_to_remove)

    # Remove isolated nodes (nodes without any edges)
    nodes_to_remove = [node for node, degree in G.degree() if degree == 0]
    G.remove_nodes_from(nodes_to_remove)

    return G

# Shortest Path Algorithm - Comparison Method
def shortest_path_extraction(n=10):
    G = nx.Graph()

    # Randomly initialize edge weights (mimic the connection between nodes)
    weights = np.random.uniform(0.1, 1.0, size=(n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.random.random() > 0.3:  # Randomly connect some nodes
                G.add_edge(i, j, weight=round(weights[i, j], 2))

    # Extract shortest paths between node pairs
    paths = dict(nx.all_pairs_dijkstra_path_length(G, weight='weight'))

    # Create a new graph based on shortest paths (we'll connect nodes according to shortest path lengths)
    G_shortest_paths = nx.Graph()
    for source, target_lengths in paths.items():
        for target, length in target_lengths.items():
            if source != target:
                G_shortest_paths.add_edge(source, target, weight=round(length, 2))

    return G_shortest_paths

# 3D Visualization for Shortest Path and DMK Networks
'''def visualize_network_3d_comparison(G, title="Network in 3D"):
    pos = nx.spring_layout(G, dim=3, seed=42)  # 3D spring layout for 3D positioning

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract 3D positions
    x_vals = [pos[i][0] for i in G.nodes()]
    y_vals = [pos[i][1] for i in G.nodes()]
    z_vals = [pos[i][2] for i in G.nodes()]

    # Plot nodes
    node_colors = ['lightgreen' if degree > 1 else 'blue' for _, degree in G.degree()]
    ax.scatter(x_vals, y_vals, z_vals, c=node_colors, s=100, depthshade=True)

    # Plot edges
    for u, v, data in G.edges(data=True):
        x_line = [pos[u][0], pos[v][0]]
        y_line = [pos[u][1], pos[v][1]]
        z_line = [pos[u][2], pos[v][2]]
        linewidth = data['weight'] * 0.5  # Reduced edge thickness
        ax.plot(x_line, y_line, z_line, color='blue' if data['weight'] <= 0.5 else 'red', linewidth=linewidth)

    ax.set_title(title)
    plt.show()

# Main Function to Run Both Methods and Compare
def main():
    # Solve using DMK Solver
    beta = 1.05
    timesteps = 300
    mu, u = dmk_solver(beta, timesteps, n=10)  # Small number of nodes (10)

    # Pre-extract the graph using DMK
    G_dmk = graph_pre_extraction(mu, threshold=0.01)
    print("Displaying the network after pre-extraction (DMK solver):")
    visualize_network_3d_comparison(G_dmk, title="Pre-extraction After DMK Solver in 3D")  # Changed to correct function

    # Filter the graph (DMK)
    G_filtered_dmk = graph_filtering(G_dmk, min_weight=0.05)
    print("Displaying the filtered network (DMK):")
    visualize_network_3d_comparison(G_filtered_dmk, title="Filtered Network (DMK Solver) in 3D")  # Changed to correct function

    # Extract network using Shortest Path Algorithm
    G_shortest_paths = shortest_path_extraction(n=10)
    print("Displaying the network using the Shortest Path Algorithm:")
    visualize_network_3d_comparison(G_shortest_paths, title="Shortest Path Network in 3D")

    # Compare the two networks on efficiency, routing capability, etc.
    compare_efficiency(G_filtered_dmk, G_shortest_paths)

# Comparison of Efficiency, Throughput, and Other Metrics
def compare_efficiency(G_dmk, G_shortest_paths):
    # Throughput - Calculate average edge weight
    dmk_throughput = np.mean([data['weight'] for u, v, data in G_dmk.edges(data=True)])
    sp_throughput = np.mean([data['weight'] for u, v, data in G_shortest_paths.edges(data=True)])

    # Network size (number of nodes and edges)
    dmk_size = (G_dmk.number_of_nodes(), G_dmk.number_of_edges())
    sp_size = (G_shortest_paths.number_of_nodes(), G_shortest_paths.number_of_edges())

    # Routing capability - Based on path length efficiency
    dmk_routing_eff = nx.average_shortest_path_length(G_dmk) if nx.is_connected(G_dmk) else float('inf')
    sp_routing_eff = nx.average_shortest_path_length(G_shortest_paths) if nx.is_connected(G_shortest_paths) else float('inf')

    # Display results
    print(f"DMK Solver Throughput: {dmk_throughput}, Size: {dmk_size}, Routing Efficiency: {dmk_routing_eff}")
    print(f"Shortest Path Throughput: {sp_throughput}, Size: {sp_size}, Routing Efficiency: {sp_routing_eff}")

    # Plot comparison
    metrics = ['Throughput', 'Routing Efficiency', 'Node Count', 'Edge Count']
    dmk_values = [dmk_throughput, dmk_routing_eff, dmk_size[0], dmk_size[1]]
    sp_values = [sp_throughput, sp_routing_eff, sp_size[0], sp_size[1]]

    plt.figure(figsize=(10, 6))
    plt.bar(metrics, dmk_values, alpha=0.6, label='DMK Solver', color='blue')
    plt.bar(metrics, sp_values, alpha=0.6, label='Shortest Path', color='green', bottom=dmk_values)
    plt.ylabel('Metric Value')
    plt.title('DMK Solver vs Shortest Path Algorithm')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()'''
def visualize_network_3d(G, title="3D Network Visualization", with_fill=False):
    pos = nx.spring_layout(G, dim=3)  # Generate layout for 3D
    
    # Extract node positions in 3D space
    xyz = np.array([pos[v] for v in sorted(G)])
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=50, node_color='black')
    
    # Draw edges
    edges = nx.draw_networkx_edges(G, pos, ax=ax, edge_color='black')
    
    if with_fill:  # Add contour-like fill if enabled
        triangulation = Delaunay(xyz[:, :2])  # Use 2D projection of 3D nodes for triangulation
        ax.plot_trisurf(xyz[:, 0], xyz[:, 1], triangulation, cmap="Greys", alpha=0.5)
    
    # Setting the title and axis labels
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.show()

def main():
    # Assuming G_dmk is your pre-extraction DMK solver graph
    G_dmk = nx.path_graph(10)  # Example placeholder graph, replace with your actual graph

    # Visualize network before DMK Solver
    visualize_network_3d(G_dmk, title="Pre-extraction Before DMK Solver in 3D", with_fill=True)
    
    # Visualize network after DMK Solver
    visualize_network_3d(G_dmk, title="Pre-extraction After DMK Solver in 3D")

if __name__ == "__main__":
    main()
