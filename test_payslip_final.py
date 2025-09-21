import os
import json
from pathlib import Path
import traceback
from paddleocr import PaddleOCR
import math
import networkx as nx
import torch
from torch_geometric.data import Data
from pyvis.network import Network
import webbrowser

# --- Import your model and config ---
from gnn_model import PayslipGNN
from config import MASTER_LABEL_LIST

# --- CONFIGURATION ---
NEW_IMAGE_PATH = Path("new_payslip_to_test.png")
TRAINED_MODEL_PATH = Path("trained_payslip_gnn.pth")
OUTPUT_VIS_FILE = Path("predicted_graph_visualization.html")

# --- Initialize OCR Tool ---
print("Initializing OCR engine...")
try:
    # Use the modern, correct parameter name
    ocr_engine = PaddleOCR(lang='en', use_textline_orientation=False)
    print("Engine initialized.")
except Exception as e:
    print(f"Failed to initialize OCR Engine: {e}")
    exit()

# --- Helper Functions ---
def safe_int(value):
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return 0

def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0

def calculate_distance(box1, box2):
    if not (box1 and len(box1) > 2 and box2 and len(box2) > 2):
        return float('inf')
    c1_x = (box1[0][0] + box1[2][0]) / 2
    c1_y = (box1[0][1] + box1[2][1]) / 2
    c2_x = (box2[0][0] + box2[2][0]) / 2
    c2_y = (box2[0][1] + box2[2][1]) / 2
    return math.sqrt((c1_x - c2_x)**2 + (c1_y - c2_y)**2)

def get_value_from_graph(graph, key_label_base):
    key_node_id = None
    for node_id, data in graph.nodes(data=True):
        if data.get('label') == f"{key_label_base}_KEY":
            key_node_id = node_id
            break
    if not key_node_id:
        return f"'{key_label_base}_KEY' not found in predicted graph."
    for neighbor_id in graph.neighbors(key_node_id):
        neighbor_data = graph.nodes[neighbor_id]
        if neighbor_data.get('label') == f"{key_label_base}_VALUE":
            return neighbor_data.get('text')
    return "Value not found or not connected."

# --- THIS IS THE ENGINE THAT USES THE "PERFECT MEMORIZER" MODEL ---
def load_and_predict_with_one_hot_model(ocr_data):
    print("--- Loading YOUR GNN model (trained on one-hot features) ---")
    
    num_classes = len(MASTER_LABEL_LIST)
    num_node_features = num_classes 
    
    model = PayslipGNN(num_node_features=num_node_features, num_classes=num_classes)
    model.load_state_dict(torch.load(TRAINED_MODEL_PATH))
    model.eval()

    print("--- Preparing DUMMY input data for your model ---")
    node_features = []
    generic_feature = [0] * num_node_features
    for _ in ocr_data:
        node_features.append(generic_feature)
        
    x = torch.tensor(node_features, dtype=torch.float)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    inference_data = Data(x=x, edge_index=edge_index)

    print("--- Getting predictions from your model ---")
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

def test_new_payslip_with_my_model(image_path):
    if not image_path.exists():
        print(f"Error: Test image not found at '{image_path}'.")
        return

    print(f"\n--- Starting Test on: {image_path.name} ---")

    try:
        # --- Part A: OCR ---
        print("1. Performing OCR...")
        # Use .predict() to avoid the deprecation warning
        result = ocr_engine.predict(str(image_path))
        
        clean_ocr_data = []
        if result and result[0]:
            lines = result[0]
            
            for line_item in lines:
                # --- FINAL, ROBUST FIX ---
                # Unpack the first three elements directly and ignore any potential extra ones.
                # This matches the deduced structure: [box, text, confidence]
                box, text, confidence, *_ = line_item
                # --- END OF FIX ---

                safe_bounding_box = [
                    [safe_int(p[0]), safe_int(p[1])] 
                    for p in box if isinstance(p, (list, tuple)) and len(p) >= 2
                ]

                clean_ocr_data.append({
                    "bounding_box": safe_bounding_box,
                    "text": text,
                    "confidence": safe_float(confidence)
                })
        else:
            print("OCR failed to find any text.")
            return
        
        print("OCR Successful. Found", len(clean_ocr_data), "text blocks.")

        print("\n--- Raw OCR Output ---")
        print(json.dumps(clean_ocr_data, indent=2))
        print("----------------------\n")

        # --- Part B: Get Predictions from YOUR Model ---
        predicted_nodes = load_and_predict_with_one_hot_model(clean_ocr_data)
        
        # --- Part C: Build Graph from Predictions ---
        print("3. Building Graph from your model's predictions...")
        payslip_graph = nx.Graph()
        
        for node in predicted_nodes:
            payslip_graph.add_node(node['uid'], **node)
        
        key_nodes = [n for n in predicted_nodes if n.get('label', '').endswith('_KEY')]
        value_nodes = [n for n in predicted_nodes if n.get('label', '').endswith('_VALUE')]
        
        for key_node in key_nodes:
            key_base = key_node['label'].replace('_KEY', '')
            potential_matches = [v for v in value_nodes if v.get('label') == f"{key_base}_VALUE"]
            if not potential_matches: continue

            valid_matches = [val for val in potential_matches if val.get('bounding_box') and len(val['bounding_box']) > 2]
            if not valid_matches: continue
            
            closest_match = min(valid_matches, key=lambda val: calculate_distance(key_node['bounding_box'], val['bounding_box']))
            if closest_match:
                payslip_graph.add_edge(key_node['uid'], closest_match['uid'])
        
        print("Graph built successfully.")

        # --- Part D: Visualize the Predicted Graph ---
        print("\n4. Generating interactive visualization of the predicted graph...")
        net = Network(height="900px", width="100%", bgcolor="#222222", font_color="white", notebook=False)
        for node_id, node_data in payslip_graph.nodes(data=True):
            title = f"PREDICTED: {node_data.get('label')}\nText: {node_data.get('text')}"
            color = "#00bfff"
            if node_data.get('label', '').endswith('_KEY'):
                color = "#ff6347"
            elif node_data.get('label', '').endswith('_VALUE'):
                color = "#90ee90"
            net.add_node(node_id, label=node_data.get('text'), title=title, color=color)
        
        for edge in payslip_graph.edges():
            net.add_edge(edge[0], edge[1])

        net.force_atlas_2based(gravity=-80)
        net.save_graph(str(OUTPUT_VIS_FILE))
        print(f"SUCCESS! Predicted graph visualization saved to: {OUTPUT_VIS_FILE}")
        webbrowser.open(f"file://{Path(OUTPUT_VIS_FILE).resolve()}")
        
        print("\n--- Test Complete ---")
        
    except Exception as e:
        print(f"\nAn error occurred during the test: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    test_new_payslip_with_my_model(NEW_IMAGE_PATH)