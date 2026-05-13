import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==========================================
# 1. Load Inputs & Setup Data
# ==========================================
print("Loading inputs...")
embeddings = np.load('text_vectors.npy')
edge_index = torch.load('massive_edge_index.pt')
df = pd.read_csv('combined_dataset.csv', encoding='latin-1')

x = torch.from_numpy(embeddings).float()
num_nodes = x.shape[0]
df = df.iloc[:num_nodes]

labels = pd.to_numeric(df['propaganda'], errors='coerce').fillna(-1).astype(int).values
y = torch.tensor(labels, dtype=torch.float)

print("Setting up Train/Test split...")
labeled_indices = np.where((labels == 1) | (labels == 0))[0]
np.random.seed(42)
np.random.shuffle(labeled_indices)

split_point = int(len(labeled_indices) * 0.8)
train_indices = labeled_indices[:split_point]
test_indices = labeled_indices[split_point:]

train_mask = torch.zeros(len(labels), dtype=torch.bool)
train_mask[train_indices] = True
test_mask = torch.zeros(len(labels), dtype=torch.bool)
test_mask[test_indices] = True

data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, test_mask=test_mask)

# ==========================================
# 2. Define The Three Models
# ==========================================

# Model 1: Graph Convolutional Network (GCN)
class GCNClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(GCNClassifier, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x.squeeze()

# Model 2: Graph Attention Network (GAT)
class GATClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(GATClassifier, self).__init__()
        # GAT uses multiple "Attention Heads" to look at different parts of the connections
        self.conv1 = GATConv(in_channels, hidden_channels // 4, heads=4)
        self.conv2 = GATConv(hidden_channels, 1, heads=1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x.squeeze()

# Model 3: GraphSAGE
class SAGEClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(SAGEClassifier, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x.squeeze()

# ==========================================
# 3. Training & Evaluation Pipeline
# ==========================================

# Store models in a dictionary to iterate through them
models_to_test = {
    "GCN": GCNClassifier(in_channels=x.shape[1], hidden_channels=128),
    "GAT": GATClassifier(in_channels=x.shape[1], hidden_channels=128),
    "GraphSAGE": SAGEClassifier(in_channels=x.shape[1], hidden_channels=128)
}

print(f"\nTraining on {len(train_indices)} nodes, Testing on {len(test_indices)} nodes...")
print("=" * 50)

for model_name, model in models_to_test.items():
    print(f"\n🚀 Training {model_name} Model...")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    
    # Train for 200 epochs
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
    # Save the specific model
    torch.save(model.state_dict(), f'{model_name.lower()}_propaganda_model.pt')
    
    # Evaluate on Test Set
    model.eval()
    with torch.no_grad():
        raw_scores = model(data.x, data.edge_index)
        probabilities = torch.sigmoid(raw_scores)
        
        test_preds = (probabilities[data.test_mask] >= 0.5).int().numpy()
        test_true = data.y[data.test_mask].int().numpy()

        print(f"--- {model_name} Final Evaluation ---")
        print(f"Accuracy:  {accuracy_score(test_true, test_preds):.4f}")
        print(f"Precision: {precision_score(test_true, test_preds, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(test_true, test_preds, zero_division=0):.4f}")
        print(f"F1-Score:  {f1_score(test_true, test_preds, zero_division=0):.4f}")
        print("-" * 35)

print("\nAll models trained and evaluated successfully!")