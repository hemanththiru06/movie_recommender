import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

movies = pd.read_csv("movies.csv")
movies['genres'] = movies['genres'].str.replace('|', ' ')

vectorizer = TfidfVectorizer()
genre_matrix = vectorizer.fit_transform(movies['genres'])

similarity = cosine_similarity(genre_matrix)

def recommend(movie_title):
    idx = movies[movies['title'].str.contains(movie_title, case=False)].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    recs = [movies.iloc[i[0]].title for i in scores[1:6]]
    return recs

st.title("🎬 Movie Recommendation System")

movie = st.text_input("Enter a movie name")

if st.button("Recommend"):
    if movie:
        recs = recommend(movie)
        st.write("### Recommended Movies:")
        for r in recs:
            st.write("•", r)
