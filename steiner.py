import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Step 1: Define the Steiner Tree Routing function
def steiner_tree_routing(G, terminals, alpha=1.0):
    # Initialize the Steiner tree
    T = nx.Graph()

    # Add terminals to the Steiner tree
    T.add_nodes_from(terminals)

    # Initialize the distance matrix
    distance_matrix = np.zeros((len(G), len(G)))

    # Calculate the shortest path distances between all pairs of nodes
    for i in range(len(G)):
        for j in range(i+1, len(G)):
            distance_matrix[i, j] = nx.shortest_path_length(G, i, j)
            distance_matrix[j, i] = distance_matrix[i, j]

    # Calculate the Steiner tree using the Dreyfus-Wagner algorithm
    for i in range(len(terminals)):
        for j in range(i+1, len(terminals)):
            # Calculate the minimum spanning tree between the two terminals
            mst = nx.minimum_spanning_tree(G.subgraph(nx.shortest_path(G, terminals[i], terminals[j])))

            # Add the minimum spanning tree to the Steiner tree
            T = nx.union(T, mst)

    # Calculate the Steiner tree cost
    cost = 0
    for u, v in T.edges():
        cost += distance_matrix[u, v]

    # Apply the alpha-scaling to the Steiner tree cost
    cost *= alpha

    return T, cost

# Step 2: Pre-extract the Graph (Network Extraction with Small Node Set)
def graph_pre_extraction(G, threshold=0.01):
    # Define edges based on thresholded edge weights
    edges = [(u, v) for u, v, w in G.edges(data='weight') if w > threshold]
    G_pre_extracted = nx.Graph()
    G_pre_extracted.add_edges_from(edges)

    return G_pre_extracted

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
    # Initial unconnected graph (before Steiner tree routing)
    G_initial = nx.Graph()
    G_initial.add_nodes_from(range(10))  # Start with 10 unconnected nodes
    print("Displaying the initial unconnected graph:")
    visualize_network_3d(G_initial, title="Initial Unconnected Nodes in 3D")

    # Add edges to the graph with random weights
    for i in range(10):
        for j in range(i+1, 10):
            G_initial.add_edge(i, j, weight=np.random.uniform(0.1 , 1.0))

    # Pre-extract the graph
    G_pre_extracted = graph_pre_extraction(G_initial, threshold=0.01)
    print("Displaying the network after pre-extraction:")
    visualize_network_3d(G_pre_extracted, title="Pre-extraction in 3D")

    # Define the terminals for the Steiner tree routing
    terminals = [0, 3, 6, 9]

    # Perform Steiner tree routing
    T, cost = steiner_tree_routing(G_pre_extracted, terminals, alpha=1.0)
    print("Displaying the Steiner tree:")
    visualize_network_3d(T, title="Steiner Tree in 3D")

    # Filter the graph to remove redundant edges
    G_filtered = graph_filtering(T, min_weight=0.05)
    print("Displaying the network after filtering:")
    visualize_network_3d(G_filtered, title="Filtered Network After Removing Redundant Edges in 3D")

if __name__ == "__main__":
    main()