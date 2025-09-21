# predict_from_json.py (FINAL HYBRID VERSION)
import json
from pathlib import Path
import math
import networkx as nx
import torch
from torch_geometric.data import Data
from pyvis.network import Network
import webbrowser
import argparse
import re # Import regex for feature creation
from sentence_transformers import SentenceTransformer # <-- NEW IMPORT

# --- Import your custom model and config files ---
from gnn_model import PayslipGNN
from config import MASTER_LABEL_LIST

# --- CONFIGURATION ---
TRAINED_MODEL_PATH = Path("trained_payslip_gnn.pth")
OUTPUT_VIS_FILE = Path("predicted_graph_visualization.html")

# --- LOAD THE PRE-TRAINED SENTENCE TRANSFORMER MODEL ---
# This is needed to create features for the test data
print("Loading Sentence Transformer model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded.")

# --- FEATURE CREATION FUNCTION (MUST MATCH THE TRAINING SCRIPT) ---
def create_hybrid_features_for_node(node, model):
    text = node.get('text', '').strip()
    # 1. Simple rule-based features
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
    # 2. Semantic word embedding
    with torch.no_grad():
        embedding = model.encode(text, convert_to_tensor=True).cpu().tolist()
    # 3. Combine them
    return simple_features + embedding

# --- Helper Functions ---
def calculate_distance(box1, box2):
    if not (box1 and len(box1) >= 4 and box2 and len(box2) >= 4): return float('inf')
    c1_x = (box1[0][0] + box1[2][0]) / 2; c1_y = (box1[0][1] + box1[2][1]) / 2
    c2_x = (box2[0][0] + box2[2][0]) / 2; c2_y = (box2[0][1] + box2[2][1]) / 2
    return math.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)

# --- GNN Prediction Engine (UPDATED FOR HYBRID FEATURES) ---
def load_and_predict_with_hybrid_features(ocr_data):
    print("--- Loading your INTELLIGENT GNN model ---")
    
    num_node_features = len(create_hybrid_features_for_node({}, embedding_model))
    num_classes = len(MASTER_LABEL_LIST)
    
    model = PayslipGNN(num_node_features=num_node_features, num_classes=num_classes)
    model.load_state_dict(torch.load(TRAINED_MODEL_PATH))
    model.eval()

    print("--- Preparing REAL hybrid features for the test data ---")
    # NO MORE DUMMY DATA. We create the same powerful features as in training.
    node_features = [create_hybrid_features_for_node(node, embedding_model) for node in ocr_data]
        
    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    inference_data = Data(x=x, edge_index=edge_index)

    print("--- Getting intelligent predictions from your model ---")
    with torch.no_grad():
        out = model(inference_data)
        predictions = out.argmax(dim=1)

    predicted_nodes = []
    int_to_label = {i: label for i, label in enumerate(MASTER_LABEL_LIST)}
    
    for i, node_data in enumerate(ocr_data):
        predicted_label_int = predictions[i].item()
        predicted_label_str = int_to_label[predicted_label_int]
        
        node_data['label'] = predicted_label_str
        node_data['uid'] = f"test_node_{i}"
        predicted_nodes.append(node_data)
        
    return predicted_nodes

# (The build_graph_and_visualize function remains the same)
def build_graph_and_visualize(predicted_nodes):
    print("3. Building Graph from the model's intelligent predictions...")
    payslip_graph = nx.Graph()
    for node in predicted_nodes: payslip_graph.add_node(node['uid'], **node)
    
    key_nodes = [n for n in predicted_nodes if n.get('label', '').endswith('_KEY')]
    value_nodes = [n for n in predicted_nodes if n.get('label', '').endswith('_VALUE')]
    
    for key_node in key_nodes:
        key_base = key_node['label'].replace('_KEY', '')
        potential_matches = [v for v in value_nodes if v.get('label') == f"{key_base}_VALUE"]
        if not potential_matches: continue
        
        closest_match = min(potential_matches, key=lambda val: calculate_distance(key_node['bounding_box'], val['bounding_box']))
        if closest_match: payslip_graph.add_edge(key_node['uid'], closest_match['uid'])
    
    print("Graph built successfully.")
    print("\n4. Generating interactive visualization of the predicted graph...")
    net = Network(height="900px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
    for node_id, node_data in payslip_graph.nodes(data=True):
        title = (f"Text: {node_data.get('text')}\nPREDICTED: {node_data.get('label')}")
        color = "#00bfff"
        if node_data.get('label', '').endswith('_KEY'): color = "#ff6347"
        elif node_data.get('label', '').endswith('_VALUE'): color = "#90ee90"
        net.add_node(node_id, label=node_data.get('text'), title=title, color=color)
    
    for edge in payslip_graph.edges(): net.add_edge(edge[0], edge[1])

    net.force_atlas_2based(gravity=-80)
    net.save_graph(str(OUTPUT_VIS_FILE))
    print(f"SUCCESS! Predicted graph visualization saved to: {OUTPUT_VIS_FILE}")
    webbrowser.open(f"file://{Path(OUTPUT_VIS_FILE).resolve()}")
    print("\n--- Test Complete ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict labels from an OCR JSON file and visualize the graph.")
    parser.add_argument("ocr_json_path", help="Path to the input OCR JSON file.")
    args = parser.parse_args()
    
    with open(args.ocr_json_path, 'r') as f: ocr_data_from_file = json.load(f)

    final_nodes = load_and_predict_with_hybrid_features(ocr_data_from_file)
    build_graph_and_visualize(final_nodes)