from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

class ContentBasedRecommender:
    def __init__(self, movies):
        self.movies = movies
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None

    def fit(self):
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies['genres'])

        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        self.indices = pd.Series(self.movies.index, index=self.movies['title']).drop_duplicates()

    def recommend(self, title, top_n=5):
        if title not in self.indices:
            return []

        idx = self.indices[title]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        movie_indices = [i[0] for i in sim_scores[1:top_n+1]]
        return self.movies['title'].iloc[movie_indices].tolist()