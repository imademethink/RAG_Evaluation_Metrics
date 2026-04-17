def precision_at_k(actual, predicted, k):
    """
    Calculates the Precision@k metric.

    Args:
        actual (set): The set of ground-truth relevant document IDs.
        predicted (list): The ordered list of IDs returned by the retriever.
        k (int): The cutoff rank.

    Returns:
        float: Precision value between 0.0 and 1.0.
    """
    # 1. Slice the list to only include the top k results
    top_k_predicted = predicted[:k]

    # 2. Count how many of these top k items exist in the actual relevant set
    relevant_count = len([doc for doc in top_k_predicted if doc in actual])

    # 3. Divide by k
    return relevant_count / k


# --- Example Usage ---
# Ground truth relevant document IDs for a specific user query
ground_truth = {101, 105, 120}

# The ordered results returned by your RAG retriever
retrieved_results = [105, 202, 101, 305, 404, 120, 505]

# Precision@3: Checks first 3 results ([105, 202, 101])
# 105 and 101 are relevant. Precision = 2/3 = 0.67
print(f"Precision@3: {precision_at_k(ground_truth, retrieved_results, 3):.2f}")

# Precision@5: Checks first 5 results ([105, 202, 101, 305, 404])
# Still only 105 and 101 are relevant. Precision = 2/5 = 0.40
print(f"Precision@5: {precision_at_k(ground_truth, retrieved_results, 5):.2f}")

