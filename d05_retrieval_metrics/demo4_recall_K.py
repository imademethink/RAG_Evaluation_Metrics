

def calculate_recall_at_k(retrieved_ids, relevant_ids, k):
    # Only look at the top k results
    top_k_retrieved = retrieved_ids[:k]

    # Count how many relevant items are in the top k (Intersection)
    hits = len(set(top_k_retrieved) & set(relevant_ids))

    # Recall = (Relevant items found) / (Total relevant items that exist)
    recall = hits / len(relevant_ids) if len(relevant_ids) > 0 else 0
    return recall


# Scenario: You have 5 relevant docs in your database
relevant_docs = {101, 105, 110, 115, 120}

# System retrieves 10 results (some relevant, some noise)
retrieved_results = [999, 105, 888, 110, 777, 101, 666, 555, 444, 120]

# Measuring how Recall improves as we give the LLM more context (higher k)
for k in [1, 3, 5, 10]:
    score = calculate_recall_at_k(retrieved_results, relevant_docs, k)
    print(f"Recall@{k}: {score:.2f}")

