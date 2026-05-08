class HybridRecommender:
    def __init__(self, content_model, collaborative_model, movies):
        self.content_model = content_model
        self.collab_model = collaborative_model
        self.movies = movies

    def recommend(self, user_id, title, top_n=5):
        content_recs = self.content_model.recommend(title, top_n=top_n*2)

        scores = []
        for movie in content_recs:
            movie_row = self.movies[self.movies['title'] == movie]

            if movie_row.empty:
                continue

            movie_id = movie_row['movieId'].values[0]
            pred_rating = self.collab_model.predict(user_id, movie_id)

            scores.append((movie, float(pred_rating)))

        scores = sorted(scores, key=lambda x: x[1], reverse=True)

        return scores[:top_n]