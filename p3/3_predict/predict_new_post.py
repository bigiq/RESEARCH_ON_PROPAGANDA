import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. Recreate the Exact Model Architecture
class GCNClassifier(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(GCNClassifier, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x.squeeze()

print("Loading models and graph data... (This takes a moment)")
# Load NLP model
nlp_model = SentenceTransformer('all-MiniLM-L6-v2')

# Load Graph Data
existing_embeddings = np.load('text_vectors.npy')
existing_edges = torch.load('massive_edge_index.pt')

# Load Trained GNN Model
gnn_model = GCNClassifier(in_channels=existing_embeddings.shape[1], hidden_channels=128)
gnn_model.load_state_dict(torch.load('gnn_propaganda_model.pt'))
gnn_model.eval()

# Set this to EXACTLY the same number you used in build_massive_edges.py
K_NEIGHBORS = 10 

# ---------------------------------------------------------
# The Inference Loop
# ---------------------------------------------------------
while True:
    print("\n" + "="*50)
    new_text = input("Enter the text of the new Reddit post (or type 'quit' to exit):\n> ")
    
    if new_text.lower() == 'quit':
        break
        
    # Step 1: Embed the new text
    new_vector = nlp_model.encode([new_text])
    
    # Step 2: Find the Top K nearest neighbors (KNN instead of Threshold)
    similarities = cosine_similarity(new_vector, existing_embeddings)[0]
    
    # np.argsort sorts from lowest to highest, so we take the last K items
    neighbor_indices = np.argsort(similarities)[-K_NEIGHBORS:]
    
    print(f"Attached new post to its {K_NEIGHBORS} closest peers in the network.")
    
    # Step 3: Temporarily add the new node to the graph
    new_node_id = existing_embeddings.shape[0] # The ID will be the very last index
    
    # Combine features
    combined_x = np.vstack([existing_embeddings, new_vector])
    x_tensor = torch.from_numpy(combined_x).float()
    
    # Combine edges (Add two directed edges for every connection to make it undirected)
    new_sources = []
    new_targets = []
    for neighbor in neighbor_indices:
        new_sources.extend([new_node_id, neighbor])
        new_targets.extend([neighbor, new_node_id])
        
    if new_sources:
        new_edges_tensor = torch.tensor([new_sources, new_targets], dtype=torch.long)
        combined_edge_index = torch.cat([existing_edges, new_edges_tensor], dim=1)
    else:
        combined_edge_index = existing_edges

    # Step 4: Run the GNN and get the prediction for the new node
    with torch.no_grad():
        raw_scores = gnn_model(x_tensor, combined_edge_index)
        probabilities = torch.sigmoid(raw_scores)
        
        # Get the probability for the very last node we just added
        new_node_prob = probabilities[new_node_id].item()
    
    print("-" * 30)
    print(f"Propaganda Probability: {new_node_prob * 100:.2f}%")
    if new_node_prob >= 0.5:
        print("Verdict: FLAGGED AS PROPAGANDA (Label: 1)")
    else:
        print("Verdict: NON-PROPAGANDA (Label: 0)")