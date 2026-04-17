import numpy as np
from sklearn.metrics import ndcg_score


# Normalized Discounted Cumulative Gain


# 1. True relevance scores for a set of retrieved documents
# Higher values = more relevant (e.g., scale of 0-3)
true_relevance = np.asarray([[3, 2, 0, 0, 1]])

# 2. Predicted scores/relevance from your RAG retriever
# (e.g., cosine similarity or cross-encoder scores)
predicted_scores = np.asarray([[0.9, 0.85, 0.1, 0.2, 0.1]])

# Calculate NDCG
# By default, it considers all results. Use k to specify NDCG@K.
score = ndcg_score(true_relevance, predicted_scores, k=3)
# score = ndcg_score(true_relevance, predicted_scores, k=None)

print(f"NDCG@3 Score: {score:.4f}")

