import torch
import torch.nn.functional as F
from pathlib import Path
import random

# Import our GNN architecture and our new central config file
from gnn_model import PayslipGNN
from config import MASTER_LABEL_LIST

# --- CONFIGURATION ---
INPUT_DATA_FILE = Path("processed_graph_data.pt")
OUTPUT_MODEL_FILE = Path("trained_payslip_gnn.pth")
NUM_EPOCHS = 500
LEARNING_RATE = 0.001

def train_gnn_model_with_embeddings():
    """
    Loads the processed graph data with text embeddings, trains the
    PayslipGNN model, and saves the final trained model.
    """
    
    if not INPUT_DATA_FILE.exists():
        print(f"Error: Processed data file not found at '{INPUT_DATA_FILE}'")
        print("Please run 'training_data_preparation.py' with text embeddings first.")
        return
        
    print("Loading processed graph data with text embeddings...")
    
    dataset = torch.load(INPUT_DATA_FILE, weights_only=False)
    
    random.shuffle(dataset)

    train_size = int(0.8 * len(dataset))
    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:]
    
    print(f"Dataset split: {len(train_dataset)} training samples, {len(val_dataset)} validation samples.")

    # --- Initialize the Model ---
    # The number of features is now determined by the embedding dimension,
    # which we can get directly from the data.
    num_node_features = dataset[0].num_node_features
    # The number of classes is the number of possible labels.
    num_classes = len(MASTER_LABEL_LIST)
    
    print(f"Model Inputs: num_node_features={num_node_features}, num_classes={num_classes}")
    
    model = PayslipGNN(num_node_features=num_node_features, num_classes=num_classes)
    print("\n--- GNN Model Architecture ---")
    print(model)

    # --- Set Up the "Teacher" ---
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.NLLLoss()

    # --- The Training Loop ---
    print("\n--- Starting Model Training ---")
    for epoch in range(NUM_EPOCHS):
        model.train()
        
        total_loss = 0
        for data in train_dataset:
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(train_dataset)

        # --- The Validation Step ---
        model.eval()
        correct = 0
        total_nodes = 0
        with torch.no_grad():
            for data in val_dataset:
                out = model(data)
                pred = out.argmax(dim=1)
                correct += int((pred == data.y).sum())
                total_nodes += data.num_nodes
        
        # Avoid division by zero if validation set is empty
        accuracy = correct / total_nodes if total_nodes > 0 else 0
        
        print(f"Epoch {epoch+1:03d}/{NUM_EPOCHS} | Avg. Training Loss: {avg_train_loss:.4f} | Validation Accuracy: {accuracy:.4f}")

    # --- Save the Final Model ---
    print("\n--- Training Complete ---")
    torch.save(model.state_dict(), OUTPUT_MODEL_FILE)
    print(f"Successfully saved trained model to: {OUTPUT_MODEL_FILE}")


if __name__ == "__main__":
    train_gnn_model_with_embeddings()