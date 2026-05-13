import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data
from torch_geometric.nn import DeepGraphInfomax, GCNConv
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load Data
embeddings = np.load('text_vectors.npy')
df = pd.read_csv('propaganda_dataset.csv')
x = torch.from_numpy(embeddings).float()

# 2. Build Edges (Threshold 0.6)
sim_matrix = cosine_similarity(embeddings)
edge_index = []
for i in range(len(sim_matrix)):
    for j in range(i + 1, len(sim_matrix)):
        if sim_matrix[i][j] >= 0.6:
            edge_index.append([i, j])
            edge_index.append([j, i]) # Undirected

edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
data = Data(x=x, edge_index=edge_index)

# 3. Define DGI Model
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv = GCNConv(in_channels, hidden_channels)

    def forward(self, x, edge_index):
        return self.conv(x, edge_index).relu()

def corruption(x, edge_index):
    return x[torch.randperm(x.size(0))], edge_index

model = DeepGraphInfomax(
    hidden_channels=128,
    encoder=GCN(x.shape[1], 128),
    summary=lambda z, *args, **kwargs: torch.sigmoid(z.mean(dim=0)),
    corruption=corruption
)

# 4. Training Loop
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
model.train()
print("Training DGI... this might take a few minutes.")

for epoch in range(1, 101):
    optimizer.zero_grad()
    pos_z, neg_z, summary = model(data.x, data.edge_index)
    loss = model.loss(pos_z, neg_z, summary)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

# 5. Export Learned Embeddings
model.eval()
z, _, _ = model(data.x, data.edge_index)
np.save('graph_embeddings.npy', z.detach().numpy())
print("Saved learned graph_embeddings.npy")