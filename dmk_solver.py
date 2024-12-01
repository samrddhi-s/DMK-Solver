import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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

# Step 4: 3D Visualization of Networks at Each Step
def visualize_network_3d(G, title="Network in 3D"):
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

# Step 5: Show Initial Nodes, Pre-extracted, and Filtered Graphs
def main():
    # Initial unconnected graph (before DMK solver)
    G_initial = nx.Graph()
    G_initial.add_nodes_from(range(10))  # Start with 10 unconnected nodes
    print("Displaying the initial unconnected graph:")
    visualize_network_3d(G_initial, title="Initial Unconnected Nodes in 3D")

    # Solve the DMK equations
    beta = 1.05
    timesteps = 300
    mu, u = dmk_solver(beta, timesteps, n=10)  # Small number of nodes (10)

    # Pre-extract the graph after solving DMK
    G_pre_extracted = graph_pre_extraction(mu, threshold=0.01)
    print("Displaying the network after pre-extraction (DMK solver):")
    visualize_network_3d(G_pre_extracted, title="Pre-extraction After DMK Solver in 3D")

    # Filter the graph to remove redundant edges
    G_filtered = graph_filtering(G_pre_extracted, min_weight=0.05)
    print("Displaying the network after filtering:")
    visualize_network_3d(G_filtered, title="Filtered Network After Removing Redundant Edges in 3D")

if __name__ == "__main__":
    main()
