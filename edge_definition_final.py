import json
from pathlib import Path
import math
from collections import defaultdict

# --- Step 1: Define paths for input and output ---
INPUT_NODES_FILE = Path("nodes.json")
OUTPUT_EDGES_FILE = Path("edges.json")

def calculate_distance(box1, box2):
    """
    Calculates the Euclidean distance between the centers of two bounding boxes.
    This helps us find the closest text blocks to a given key.
    """
    # Calculate center of box 1
    c1_x = (box1[0][0] + box1[2][0]) / 2
    c1_y = (box1[0][1] + box1[2][1]) / 2
    
    # Calculate center of box 2
    c2_x = (box2[0][0] + box2[2][0]) / 2
    c2_y = (box2[0][1] + box2[2][1]) / 2
    
    # Euclidean distance formula
    return math.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)

def create_semantic_edges():
    """
    Loads all nodes, groups them by source file, and creates semantic
    edges connecting KEY labels to their nearest corresponding VALUE labels.
    """
    
    with open(INPUT_NODES_FILE, 'r') as f:
        all_nodes = json.load(f)

    nodes_by_file = defaultdict(list)
    for node in all_nodes:
        nodes_by_file[node['source_file']].append(node)
        
    print(f"Loaded and grouped {len(all_nodes)} nodes from {len(nodes_by_file)} files.")

    all_edges = []
    
    for filename, nodes in nodes_by_file.items():
        print(f"Processing nodes for: {filename}")
        
        key_nodes = [n for n in nodes if n.get('label', '').endswith('_KEY')]
        value_nodes = [n for n in nodes if n.get('label', '').endswith('_VALUE')]
        
        for key_node in key_nodes:
            key_base_label = key_node['label'].replace('_KEY', '')
            
            potential_matches = [
                v for v in value_nodes if v.get('label') == f"{key_base_label}_VALUE"
            ]
            
            if not potential_matches:
                continue

            closest_match = None
            min_distance = float('inf')
            
            for value_node in potential_matches:
                # --- NEW, STRONGER ROBUSTNESS CHECK ---
                # 1. Get the bounding boxes safely using .get()
                box1 = key_node.get("bounding_box")
                box2 = value_node.get("bounding_box")

                # 2. Check if both boxes exist AND have the correct shape (at least 3 points)
                if box1 and box2 and len(box1) > 2 and len(box2) > 2:
                    distance = calculate_distance(box1, box2)
                    if distance < min_distance:
                        min_distance = distance
                        closest_match = value_node
                # If a bounding_box is missing or malformed, we simply ignore this pair.
                # --- END OF CHECK ---
            
            if closest_match:
                edge = {
                    "from": key_node['uid'],
                    "to": closest_match['uid'],
                    "label": "key_value_pair"
                }
                all_edges.append(edge)

    print(f"\nProcessed all files. Total edges created: {len(all_edges)}")
    
    with open(OUTPUT_EDGES_FILE, 'w') as f:
        json.dump(all_edges, f, indent=4)
        
    print(f"Successfully created the master edge file: {OUTPUT_EDGES_FILE}")


if __name__ == "__main__":
    create_semantic_edges()