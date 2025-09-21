# training_data_preparation.py (HYBRID VERSION with Word Embeddings)
import json
from pathlib import Path
from collections import defaultdict
import torch
from torch_geometric.data import Data
import re
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION (PART 1) ---
# We import the master list from our central config file at the top
from config import MASTER_LABEL_LIST

# --- CONFIGURATION (PART 2) ---
INPUT_NODES_FILE = Path("nodes.json")
INPUT_EDGES_FILE = Path("edges.json")
OUTPUT_DATA_FILE = Path("processed_graph_data.pt")
label_to_int = {label: i for i, label in enumerate(MASTER_LABEL_LIST)}
NUM_CLASSES = len(MASTER_LABEL_LIST)

# --- LOAD THE PRE-TRAINED SENTENCE TRANSFORMER MODEL ---
# This will download the model the first time you run it.
print("Loading Sentence Transformer model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded.")

# --- HYBRID FEATURE ENGINEERING FUNCTION ---
def create_hybrid_features_for_node(node, model):
    """
    Creates a powerful hybrid feature vector combining simple clues and semantic word embeddings.
    """
    text = node.get('text', '').strip()
    
    # 1. Our simple rule-based features (the "clues")
    simple_features = [
        1 if text.isdigit() else 0,
        1 if text.isalpha() else 0,
        1 if text.isalnum() else 0,
        1 if text.isupper() else 0,
        1 if re.search(r'[\d,]+\.\d{2}', text) else 0,
        1 if re.search(r'\d{1,2}/\d{1,2}/\d{2,4}', text) else 0,
        1 if any(c in text for c in ['Rs.', '$', '₹']) else 0,
        min(len(text) / 20.0, 1.0)
    ]
    
    # 2. The powerful semantic word embedding
    with torch.no_grad(): # We don't need to compute gradients here
        embedding = model.encode(text, convert_to_tensor=True).cpu().tolist()

    # 3. Combine them into one powerful hybrid vector
    return simple_features + embedding

# --- MAIN SCRIPT ---
def prepare_hybrid_training_data():
    print("Loading nodes.json and edges.json...")
    with open(INPUT_NODES_FILE, 'r') as f: all_nodes = json.load(f)
    with open(INPUT_EDGES_FILE, 'r') as f: all_edges = json.load(f)

    nodes_by_file = defaultdict(list)
    for node in all_nodes: nodes_by_file[node['source_file']].append(node)
        
    edges_by_file = defaultdict(list)
    for edge in all_edges:
        parts = edge['from'].split('_node_')
        if len(parts) > 0:
            base_name = parts[0]
            source_file = f"{base_name}.json"
            edges_by_file[source_file].append(edge)

    print(f"Data loaded. Found {len(nodes_by_file)} payslip graphs to process.")
    
    graph_data_list = []

    for filename, nodes in nodes_by_file.items():
        if not nodes: continue
        print(f"Processing graph for: {filename}")
        
        node_features, ground_truth_labels = [], []
        uid_to_local_index = {node['uid']: i for i, node in enumerate(nodes)}
        
        for node in nodes:
            ground_truth_labels.append(label_to_int.get(node['label'], label_to_int['OTHER']))
            # Use our new hybrid function
            features = create_hybrid_features_for_node(node, embedding_model)
            node_features.append(features)

        x = torch.tensor(node_features, dtype=torch.float)
        y = torch.tensor(ground_truth_labels, dtype=torch.long)
        
        edge_list = []
        for edge in edges_by_file.get(filename, []):
            source = uid_to_local_index.get(edge['from'])
            target = uid_to_local_index.get(edge['to'])
            if source is not None and target is not None:
                edge_list.append([source, target])
                edge_list.append([target, source])

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous() if edge_list else torch.empty((2, 0), dtype=torch.long)
        
        graph_data = Data(x=x, edge_index=edge_index, y=y)
        graph_data_list.append(graph_data)

    print(f"\nProcessed all files. Created {len(graph_data_list)} graph data objects with HYBRID features.")
    torch.save(graph_data_list, OUTPUT_DATA_FILE)
    print(f"Successfully saved HYBRID ML-ready dataset to: {OUTPUT_DATA_FILE}")


if __name__ == "__main__":
    # --- THIS LINE WAS MISSING BEFORE ---
    from config import MASTER_LABEL_LIST
    # --- END OF FIX ---
    prepare_hybrid_training_data()