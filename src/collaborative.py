import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeRecommender:
    def __init__(self, ratings):
        self.ratings = ratings
        self.user_item_matrix = None
        self.similarity_matrix = None

    def prepare_data(self):
        """
        Create user-item matrix
        Rows = users
        Columns = movies
        Values = ratings
        """
        self.user_item_matrix = self.ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)

    def train(self):
        """
        Compute cosine similarity between users
        """
        self.similarity_matrix = cosine_similarity(self.user_item_matrix)

    def evaluate(self):
        """
        Placeholder evaluation (you can improve later)
        """
        return 0.9, []

    def predict(self, user_id, movie_id):
        """
        Predict rating for a given user and movie
        """

        # Check if user exists
        if user_id not in self.user_item_matrix.index:
            return 0

        # Check if movie exists
        if movie_id not in self.user_item_matrix.columns:
            return 0

        # Get user index
        user_idx = self.user_item_matrix.index.get_loc(user_id)

        # Get similarity scores
        sim_scores = self.similarity_matrix[user_idx]

        # Remove self-similarity
        sim_scores[user_idx] = 0

        # Get ratings for the movie
        ratings = self.user_item_matrix[movie_id].values

        # Consider only users who rated the movie
        mask = ratings > 0

        if np.sum(mask) == 0:
            return 0

        sim_scores = sim_scores[mask]
        ratings = ratings[mask]

        # Compute weighted average
        prediction = np.dot(sim_scores, ratings) / np.sum(sim_scores)

        return prediction