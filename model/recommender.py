import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load saved files
try:
    encoder = pickle.load(open("model/encoder.pkl", "rb"))
    df = pickle.load(open("model/data.pkl", "rb"))
    encoded_features = pickle.load(open("model/features.pkl", "rb"))
except FileNotFoundError:
    encoder = None
    df = None
    encoded_features = None

def recommend_gifts(user_input, top_n=3):
    if encoder is None or df is None or encoded_features is None:
        return ["Model not trained yet. Please run model/train_model.py first."]
        
    user_df = np.array([user_input])
    user_encoded = encoder.transform(user_df)

    similarity_scores = cosine_similarity(user_encoded, encoded_features)
    scores = list(enumerate(similarity_scores[0]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for idx, score in scores:
        if score > 0:
            item = df.iloc[idx]
            recommendations.append({
                "name": item["gift_name"],
                "image": item["image_url"],
                "link": item["buy_link"]
            })
        if len(recommendations) == top_n:
            break

    return recommendations
