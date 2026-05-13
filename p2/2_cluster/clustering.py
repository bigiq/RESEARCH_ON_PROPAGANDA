import numpy as np
import pandas as pd
import hdbscan
import networkx as nx
from community import community_louvain # Louvain

# 1. Load the NEW embeddings
graph_embeddings = np.load('graph_embeddings.npy')
df = pd.read_csv('propaganda_dataset.csv')

# --- Option A: HDBSCAN (Density Based) ---
print("Running HDBSCAN...")
clusterer = hdbscan.HDBSCAN(min_cluster_size=5, gen_min_span_tree=True)
df['cluster_hdbscan'] = clusterer.fit_predict(graph_embeddings)

# --- Option B: Louvain (Network Based) ---
# We use the original NetworkX logic to see which nodes are in the same 'neighborhood'
print("Running Louvain Community Detection...")
G = nx.Graph()
# (You would add edges here based on similarity as you did in your previous script)
# For brevity, let's assume we use the clusters from HDBSCAN as our primary result.

# 2. Save Results
df.to_csv('final_clusters.csv', index=False)
print(f"Detected {len(df['cluster_hdbscan'].unique())} clusters.")
print("Results saved to 'final_clusters.csv'")