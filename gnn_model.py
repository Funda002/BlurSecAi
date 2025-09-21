import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

# The PayslipGNN class definition is perfect and does not need to change.
class PayslipGNN(torch.nn.Module):
    """
    A Graph Neural Network model for classifying nodes in a payslip graph.
    """
    def __init__(self, num_node_features, num_classes):
        super().__init__()
        hidden_dim = 128
        self.conv1 = SAGEConv(num_node_features, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

# This part allows us to run the script directly to see a summary of the model.
if __name__ == '__main__':
    # We import the master list from our central config file.
    from config import MASTER_LABEL_LIST
    
    # --- THIS IS THE KEY PART FOR THIS STEP ---
    # For one-hot encoding, the number of features is the same as the number of classes.
    num_features = len(MASTER_LABEL_LIST)
    num_classes = len(MASTER_LABEL_LIST)
    
    # Instantiate the model with the correct dimensions
    model = PayslipGNN(num_node_features=num_features, num_classes=num_classes)
    
    print("--- GNN Model Architecture (Configured for One-Hot Input) ---")
    print(model)
    print(f"\nInput feature size: {num_features}")
    print(f"Output prediction size: {num_classes}")