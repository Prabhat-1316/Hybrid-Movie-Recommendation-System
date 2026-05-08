# python -m venv venv
# venv\Scripts\activate

from src.data_preprocessing import load_data, preprocess_data
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender

# Load data
movies, ratings = load_data("data/raw/movies.csv", "data/raw/ratings.csv")

# Preprocess
data = preprocess_data(movies, ratings)

# Content-based
content_model = ContentBasedRecommender(movies)
content_model.fit()

print(content_model.recommend("Toy Story (1995)"))

# Collaborative
collab_model = CollaborativeRecommender(ratings)
collab_model.prepare_data()
collab_model.train()

rmse, preds = collab_model.evaluate()
print("RMSE:", rmse)

# Hybrid
hybrid_model = HybridRecommender(content_model, collab_model, movies)
print(hybrid_model.recommend(1, "Toy Story (1995)"))

from src.evaluation import precision_at_k, recall_at_k

# Example fake predictions for evaluation (since we removed surprise)
class DummyPred:
    def __init__(self, est):
        self.est = est

# Convert hybrid output to prediction format
dummy_preds = [DummyPred(score) for _, score in hybrid_model.recommend(1, "Toy Story (1995)")]

precision = precision_at_k(dummy_preds)
recall = recall_at_k(dummy_preds)

print("Precision@K:", precision)
print("Recall@K:", recall)

from src.visualization import plot_precision_recall, plot_model_comparison

plot_precision_recall(precision, recall)
plot_model_comparison()