import faiss
import numpy as np
import torch
import time

# 1. Load Data
print("Loading embeddings...")
embeddings = np.load('text_vectors.npy').astype('float32')
num_nodes, dim = embeddings.shape
print(f"Loaded {num_nodes} nodes with dimension {dim}.")

# 2. Prepare FAISS Index
print("Normalizing vectors and building FAISS index...")
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# 3. KNN Search (Connect each node to its Top K most similar peers)
k_neighbors = 10 # You can change this to 15 or 20 if you want a denser graph
batch_size = 10000 
start_time = time.time()

# Pre-allocate numpy arrays for exactly the number of edges we expect
print(f"Allocating memory for exactly {num_nodes * k_neighbors} edges...")
sources = np.zeros(num_nodes * k_neighbors, dtype=np.int64)
targets = np.zeros(num_nodes * k_neighbors, dtype=np.int64)

print(f"Finding top {k_neighbors} connections for each node...")
edge_idx = 0

for i in range(0, num_nodes, batch_size):
    end = min(i + batch_size, num_nodes)
    batch = embeddings[i:end]
    
    # index.search finds the Top K most similar vectors. 
    # We ask for k+1 because the node will always find itself as the #1 closest match.
    D, I = index.search(batch, k_neighbors + 1)
    
    for j in range(end - i):
        query_node = i + j
        neighbors = I[j] # This is a list of the closest node IDs
        
        count = 0
        for neighbor in neighbors:
            if neighbor != query_node and count < k_neighbors: # Ignore the self-loop and cap at k neighbors
                sources[edge_idx] = query_node
                targets[edge_idx] = neighbor
                edge_idx += 1
                count += 1
                
    elapsed = time.time() - start_time
    progress = (end / num_nodes) * 100
    rate = end / elapsed
    remaining = num_nodes - end
    eta_min = (remaining / rate) / 60 if rate > 0 else 0
    
    print(f"Processed {end}/{num_nodes} nodes ({progress:.1f}%) | ETA: {eta_min:.1f} min")

# Trim arrays just in case a few nodes didn't find a full set of unique neighbors
sources = sources[:edge_idx]
targets = targets[:edge_idx]

# 4. Save directly to PyTorch format
print("\nConverting to PyTorch edge_index format...")
edge_index = torch.tensor([sources, targets], dtype=torch.long)
torch.save(edge_index, 'massive_edge_index.pt')
print(f"Success! Saved 'massive_edge_index.pt' with {edge_index.shape[1]} total edges.")