import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load data
df = pd.read_csv('propaganda_dataset.csv')
# Combine title and text in case 'text' is empty
df['full_content'] = df['title'].fillna('') + " " + df['text'].fillna('')
texts = df['full_content'].tolist()

# 2. Generate Embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding text... please wait.")
embeddings = model.encode(texts)

# 3. Save the vectors to a binary file
np.save('text_vectors.npy', embeddings)
print("Vectors saved as 'text_vectors.npy'")