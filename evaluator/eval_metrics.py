import math
from typing import List

def dcg_at_k(relevances: List[int], k: int) -> float:
    relevances = relevances[:k]
    score = 0.0
    for i, rel in enumerate(relevances):
        score += rel / math.log2(i + 2)
    return score

def ndcg_at_k(relevances: List[int], k: int) -> float:
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = dcg_at_k(ideal_relevances, k)
    if not idcg:
        return 0.0
    return dcg_at_k(relevances, k) / idcg

def rr_at_k(relevances: List[int], k: int) -> float:
    relevances = relevances[:k]
    for i, rel in enumerate(relevances):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0

def precision_at_k(relevances: List[int], k: int) -> float:
    relevances = relevances[:k]
    if not relevances: return 0.0
    return sum([1 for r in relevances if r > 0]) / k

def evaluate_retrieval(query: str, retrieved_doc_ids: List[str], ground_truth_ids: List[str], k: int = 5):
    """
    Đánh giá retrieval bằng cách xác định rel=1 nếu retrieved id nằm trong ground truth.
    """
    relevances = [1 if doc_id in ground_truth_ids else 0 for doc_id in retrieved_doc_ids]
    return {
        "ndcg@k": ndcg_at_k(relevances, k),
        "mrr@k": rr_at_k(relevances, k),
        "precision@k": precision_at_k(relevances, k)
    }

if __name__ == "__main__":
    # Test
    gt = ["id1", "id2"]
    retrived = ["id3", "id1", "id4", "id2", "id5"]
    res = evaluate_retrieval("test query", retrived, gt, k=5)
    print("Evaluation result:", res)
