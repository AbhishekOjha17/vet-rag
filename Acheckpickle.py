import pickle
import numpy as np

# Load BM25
with open("bm25_index.pkl", "rb") as f:
    data = pickle.load(f)

# Query
query = "dog vomiting"
tokens = query.split()

# Get scores
print(dir(data))
# scores = bm25.get_scores(tokens)

print(type(data))
print(data.keys())

bm25 = data['bm25']

scores = bm25.get_scores(tokens)

# Top results
top_k = 5
top_indices = np.argsort(scores)[::-1][:top_k]
print(bm25.__dict__)
print("Top docs:", top_indices)