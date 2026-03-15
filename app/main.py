from fastapi import FastAPI
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

app = FastAPI(title="Movie Recommendation API")

movies = pd.DataFrame({
    "title": [
        "Avatar",
        "Titanic",
        "The Avengers",
        "Interstellar",
        "The Dark Knight",
        "Guardians of the Galaxy",
        "Inception",
        "Star Wars"
    ],
    "genre": [
        "action sci-fi",
        "romance drama",
        "action superhero",
        "sci-fi space",
        "action crime",
        "action sci-fi comedy",
        "sci-fi thriller",
        "sci-fi space"
    ]
})

vectorizer = CountVectorizer()
matrix = vectorizer.fit_transform(movies["genre"])

similarity = cosine_similarity(matrix)

@app.get("/recommend/{movie_name}")
def recommend(movie_name: str):
    movie_index = movies[movies["title"].str.lower() == movie_name.lower()].index
    
    if len(movie_index) == 0:
        return {"error": "Movie not found"}
    
    movie_index = movie_index[0]
    
    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:6]
    
    recommendations = [movies.iloc[i[0]]["title"] for i in scores]
    
    return {
        "movie": movie_name,
        "recommendations": recommendations
    }