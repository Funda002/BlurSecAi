import json
from pathlib import Path
import networkx as nx
from pyvis.network import Network
import webbrowser

# --- CONFIGURATION ---
INPUT_NODES_FILE = Path("nodes.json")
INPUT_EDGES_FILE = Path("edges.json")
OUTPUT_VIS_FILE = Path("graph_visualization.html")

# --- Step 2: Choose a payslip to visualize ---
# Let's pick one of the first payslips as our example.
# You can change this string to any other filename to visualize a different one.
# Make sure to use the name of the file as it appears in the `source_file` field in nodes.json
# For example: "abbreviated_payslip_1_final.json"
TARGET_FILE_TO_VISUALIZE = "abbreviated_payslip_1_final.json"


def visualize_payslip_graph():
    """
    Loads all nodes and edges, filters them for a single target payslip,
    and creates an interactive HTML visualization of its graph.
    """
    
    # --- Step 1: Load the data ---
    print("Loading nodes and edges...")
    with open(INPUT_NODES_FILE, 'r') as f:
        all_nodes = json.load(f)
    with open(INPUT_EDGES_FILE, 'r') as f:
        all_edges = json.load(f)

    # --- Step 3: Filter the data for our target payslip ---
    print(f"Filtering data for target file: {TARGET_FILE_TO_VISUALIZE}")
    
    target_nodes = [n for n in all_nodes if n['source_file'] == TARGET_FILE_TO_VISUALIZE]
    
    # Get the unique IDs (uid) of the nodes we just filtered.
    target_node_ids = {n['uid'] for n in target_nodes}
    
    # Filter the edges to include only those that connect two of our target nodes.
    target_edges = [
        e for e in all_edges 
        if e['from'] in target_node_ids and e['to'] in target_node_ids
    ]

    if not target_nodes:
        print(f"Error: No nodes found for the target file '{TARGET_FILE_TO_VISUALIZE}'.")
        print("Please check if the filename is correct.")
        return

    print(f"Found {len(target_nodes)} nodes and {len(target_edges)} edges for the target payslip.")

    # --- Step 4 & 5 & 6: Build the graph using networkx ---
    # This is not strictly necessary for pyvis, but it's good practice.
    # We will build directly with pyvis for simplicity.
    
    # --- Step 7: Generate the interactive visualization using pyvis ---
    print("Generating interactive visualization with pyvis...")
    
    net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=False)

    # Add the filtered nodes to the pyvis network
    for node in target_nodes:
        node_id = node['uid']
        label = node['text']
        title = f"Label: {node['label']}\nUID: {node['uid']}" # This appears on hover
        
        # Color-code the nodes based on their label type for better readability
        color = "#00bfff" # Default color
        if node['label'].endswith('_KEY'):
            color = "#ff6347" # Red for keys
        elif node['label'].endswith('_VALUE'):
            color = "#90ee90" # Green for values
        
        net.add_node(node_id, label=label, title=title, color=color)

    # Add the filtered edges to the pyvis network
    for edge in target_edges:
        net.add_edge(edge['from'], edge['to'])

    # Configure physics for better layout
    net.force_atlas_2based()
    
    # Save the visualization to an HTML file
    net.save_graph(str(OUTPUT_VIS_FILE))
    
    print(f"\nSUCCESS! Graph visualization saved to: {OUTPUT_VIS_FILE}")
    print("Opening the file in your default web browser...")
    
    # Automatically open the generated HTML file in a new browser tab
    webbrowser.open(f"file://{Path(OUTPUT_VIS_FILE).resolve()}")


if __name__ == "__main__":
    visualize_payslip_graph()