import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd

from src.data_preprocessing import load_data
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender
st.set_page_config(page_title="Movie Recommender", layout="centered")
# Load data
movies, ratings = load_data("data/raw/movies.csv", "data/raw/ratings.csv")

# Initialize models
content_model = ContentBasedRecommender(movies)
content_model.fit()

collab_model = CollaborativeRecommender(ratings)
collab_model.prepare_data()
collab_model.train()

hybrid_model = HybridRecommender(content_model, collab_model, movies)

# UI
st.title("🎬 Movie Recommendation System")

# Dropdown
movie_list = movies['title'].values
selected_movie = st.selectbox("Choose a movie:", movie_list)

user_id = st.number_input("Enter User ID:", min_value=1, max_value=1000, value=1)

if st.button("Recommend"):
    st.subheader("📌 Content-Based Recommendations")
    content_recs = content_model.recommend(selected_movie)
    for movie in content_recs:
        st.write(f"🎬 {movie}")

    st.subheader("🤝 Hybrid Recommendations")
    hybrid_recs = hybrid_model.recommend(user_id, selected_movie)

    for movie, score in hybrid_recs:
        st.write(f"{movie} ⭐ {round(score, 2)}")