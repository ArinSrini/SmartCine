import pandas as pd
import numpy as np
from ast import literal_eval
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Importing the relevant datasets
metadata = pd.read_csv("/Users/Arindham/VIT/6th Semester/AI/AI Project/Movie Chatbot/archive/movies_metadata.csv")
ratings = pd.read_csv("/Users/Arindham/VIT/6th Semester/AI/AI Project/Movie Chatbot/archive/ratings.csv")
credits = pd.read_csv("/Users/Arindham/VIT/6th Semester/AI/AI Project/Movie Chatbot/archive/credits.csv")
keywords = pd.read_csv("/Users/Arindham/VIT/6th Semester/AI/AI Project/Movie Chatbot/archive/keywords.csv")

# Data Exploration
print("metadata shape:", metadata.shape)
print("metadata columns name:", metadata.columns)
print()

print("ratings shape:", ratings.shape)
print("ratings columns name:", list(ratings.columns))
print()

print("credits shape:", credits.shape)
print("columns name:", list(credits.columns))
print()

print("keywords shape:", keywords.shape)
print("columns name:", list(keywords.columns))
print()

# Cutting the data to reduce resource use
metadata = metadata.iloc[0:10000, :]
keywords['id'] = keywords['id'].astype('int')
credits['id'] = credits['id'].astype('int')
metadata['id'] = metadata['id'].astype('int')
metadata = metadata.merge(credits, on='id')
metadata = metadata.merge(keywords, on='id')

# Data Cleaning
features = ['cast', 'crew', 'keywords', 'genres']
for feature in features:
    metadata[feature] = metadata[feature].apply(literal_eval)

def get_director(x):
    for i in x:
        if i['job'] == 'Director':
            return i['name']
    return np.nan

def get_list(x):
    if isinstance(x, list):
        names = [i['name'] for i in x]
        if len(names) > 3:
            names = names[:3]
        return names
    return []

metadata['director'] = metadata['crew'].apply(get_director)

features = ['cast', 'keywords', 'genres']
for feature in features:
    metadata[feature] = metadata[feature].apply(get_list)

def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    else:
        if isinstance(x, str):
            return str.lower(x.replace(" ", ""))
        else:
            return ''

features = ['cast', 'keywords', 'director', 'genres']
for feature in features:
    metadata[feature] = metadata[feature].apply(clean_data)

def create_soup(x):
    return ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director'] + ' ' + ' '.join(x['genres'])

metadata['soup'] = metadata.apply(create_soup, axis=1)

# Recommendation Model
def make_recommendation(metadata=metadata):
    new_row = metadata.iloc[-1, :].copy()

    # Getting the new wordsoup from the user
    search_terms = get_searchTerms()
    new_row.iloc[-1] = " ".join(search_terms)

    # Adding the new row to the dataset
    metadata = metadata.append(new_row)

    # Vectorizing the entire matrix
    count = CountVectorizer(stop_words='english')
    count_matrix = count.fit_transform(metadata['soup'])

    # Running pairwise cosine similarity
    cosine_sim = cosine_similarity(count_matrix, count_matrix)

    # Sorting cosine similarities by highest to lowest
    sim_scores = list(enumerate(cosine_sim[-1, :]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Matching the similarities to the movie titles and ids
    ranked_titles = []
    for i in range(1, 11):
        indx = sim_scores[i][0]
        ranked_titles.append([metadata['title'].iloc[indx], metadata['imdb_id'].iloc[indx], metadata['poster_path'].iloc[indx]])

    return ranked_titles

# Function to get user's input
def get_genres():
    genres = input("What Movie Genre are you interested in (if multiple, please separate them with a comma)? [Type 'skip' to skip this question] ")
    genres = " ".join(["".join(n.split()) for n in genres.lower().split(',')])
    return genres

def get_actors():
    actors = input("Who are some actors within the genre that you love (if multiple, please separate them with a comma)? [Type 'skip' to skip this question] ")
    actors = " ".join(["".join(n.split()) for n in actors.lower().split(',')])
    return actors

def get_directors():
    directors = input("Who are some directors within the genre that you love (if multiple, please separate them with a comma)? [Type 'skip' to skip this question] ")
    directors = " ".join(["".join(n.split()) for n in directors.lower().split(',')])
    return directors

def get_keywords():
    keywords = input("What are some of the keywords that describe the movie you want to watch, like elements of the plot, whether or not it is about friendship, etc? (if multiple, please separate them with a comma)? [Type 'skip' to skip this question] ")
    keywords = " ".join(["".join(n.split()) for n in keywords.lower().split(',')])
    return keywords

def get_searchTerms():
    searchTerms = [] 
    genres = get_genres()
    if genres != 'skip':
        searchTerms.append(genres)

    actors = get_actors()
    if actors != 'skip':
        searchTerms.append(actors)

    directors = get_directors()
    if directors != 'skip':
        searchTerms.append(directors)

    keywords = get_keywords()
    if keywords != 'skip':
        searchTerms.append(keywords)
  
    return searchTerms

# Generate recommendations
recommendations = make_recommendation(metadata)

# Display recommendations with posters and titles
for title, imdb_id, poster_path in recommendations:
    if poster_path:  # Check if poster_path is not null
        image_link = f"https://image.tmdb.org/t/p/original/{poster_path}"
        display(HTML(f"<div><img src='{image_link}' style='width: 120px; margin: 0px; float: left; border: 1px solid black;' /><p>{title}</p></div>"))
