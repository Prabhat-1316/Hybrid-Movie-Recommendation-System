def precision_at_k(predictions, k=5, threshold=3.5):
    predictions = sorted(predictions, key=lambda x: x.est, reverse=True)

    top_k = predictions[:k]
    relevant = sum((pred.est >= threshold) for pred in top_k)

    return relevant / k


def recall_at_k(predictions, k=5, threshold=3.5):
    predictions = sorted(predictions, key=lambda x: x.est, reverse=True)

    top_k = predictions[:k]
    relevant = sum((pred.est >= threshold) for pred in top_k)

    total_relevant = sum((pred.est >= threshold) for pred in predictions)

    if total_relevant == 0:
        return 0

    return relevant / total_relevant