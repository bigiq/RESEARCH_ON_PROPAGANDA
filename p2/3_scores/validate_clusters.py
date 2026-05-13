import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score

# 1. Load the learned embeddings and the cluster labels
embeddings = np.load('graph_embeddings.npy')
df = pd.read_csv('final_clusters.csv')

# 2. Prepare data
# Important: Metrics cannot be calculated on "Noise" (Cluster -1)
# So we filter out the noise points for a fair assessment
valid_indices = df['cluster_hdbscan'] != -1
features = embeddings[valid_indices]
labels = df.loc[valid_indices, 'cluster_hdbscan']

# 3. Calculate Scores
print("Calculating Validation Metrics...")
print("-" * 30)

if len(set(labels)) > 1:
    # Silhouette Score (The "Cilo" score)
    sil_avg = silhouette_score(features, labels)
    
    # Davies-Bouldin Index
    dbi_score = davies_bouldin_score(features, labels)

    print(f"Silhouette Score (Higher = Better): {sil_avg:.4f}")
    print(f"Davies-Bouldin Index (Lower = Better): {dbi_score:.4f}")
    
    # Interpretation
    if sil_avg > 0.5:
        print("\nInterpretation: Strong structure found!")
    elif sil_avg > 0.2:
        print("\nInterpretation: Reasonable overlap, but distinct groups exist.")
    else:
        print("\nInterpretation: Weak structure. The clusters are very close together.")
else:
    print("Error: Not enough clusters found to calculate scores.")