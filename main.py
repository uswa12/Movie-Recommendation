import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split


# 1. Load Dataset
columns = ["user_id", "item_id", "rating", "timestamp"]
ratings = pd.read_csv("ml-100k/u.data", sep="\t", names=columns)

# 2. Train-Test Split
train, test = train_test_split(ratings, test_size=0.2, random_state=42)

# User-Item Matrices
train_matrix = train.pivot_table(index="user_id", columns="item_id", values="rating").fillna(0)
test_matrix = test.pivot_table(index="user_id", columns="item_id", values="rating").fillna(0)

# 3. User-Based Collaborative Filtering
user_similarity = cosine_similarity(train_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=train_matrix.index, columns=train_matrix.index)

def recommend_userCF(user_id, N=5):
    if user_id not in train_matrix.index:
        return pd.Series([], dtype=float)

    sim_scores = user_similarity_df[user_id].copy()
    sim_scores[user_id] = 0  # ignore self

    weighted_ratings = np.dot(sim_scores, train_matrix.values)
    if sim_scores.sum() > 0:
        weighted_ratings /= sim_scores.sum()

    already_rated = train_matrix.loc[user_id] > 0
    recommendations = pd.Series(weighted_ratings, index=train_matrix.columns)
    recommendations = recommendations[~already_rated]
    return recommendations.sort_values(ascending=False).head(N)

# 4. Item-Based Collaborative Filtering
item_similarity = cosine_similarity(train_matrix.T)
item_similarity_df = pd.DataFrame(item_similarity, index=train_matrix.columns, columns=train_matrix.columns)

def recommend_itemCF(user_id, N=5):
    if user_id not in train_matrix.index:
        return pd.Series([], dtype=float)

    user_ratings = train_matrix.loc[user_id].values
    scores = np.dot(user_ratings, item_similarity_df.values)

    already_rated = train_matrix.loc[user_id] > 0
    scores[already_rated.values] = -np.inf

    recommendations = pd.Series(scores, index=train_matrix.columns)
    return recommendations.sort_values(ascending=False).head(N)

# 5. SVD (Matrix Factorization)
svd = TruncatedSVD(n_components=20, random_state=42)
U = svd.fit_transform(train_matrix.values)
Vt = svd.components_
reconstructed = np.dot(U, Vt)

def recommend_svd(user_id, N=5):
    if user_id not in train_matrix.index:
        return pd.Series([], dtype=float)

    user_index = train_matrix.index.get_loc(user_id)
    scores = reconstructed[user_index]

    already_rated = train_matrix.loc[user_id] > 0
    scores[already_rated.values] = -np.inf

    top_items = np.argsort(scores)[::-1][:N]
    return pd.Series(scores[top_items], index=train_matrix.columns[top_items])

# 6. Precision@K Evaluation
def precision_at_k(user_id, rec_func, k=5, rel_threshold=4):
    recs = rec_func(user_id, N=k).index
    actual = test[(test.user_id == user_id) & (test.rating >= rel_threshold)].item_id.values
    if len(actual) == 0:
        return None
    relevant = set(actual)
    recommended = set(recs)
    return len(relevant & recommended) / k

# 7. Run Examples & Evaluate
print("UserCF Recommendations for User 1:")
print(recommend_userCF(1, N=5))

print("\nItemCF Recommendations for User 1:")
print(recommend_itemCF(1, N=5))

print("\nSVD Recommendations for User 1:")
print(recommend_svd(1, N=5))

# Evaluate Precision@5
def evaluate_model(rec_func, name, k=5):
    precs = [precision_at_k(u, rec_func, k=k) for u in test.user_id.unique()]
    precs = [p for p in precs if p is not None]
    score = np.mean(precs)
    print(f"Average Precision@{k} ({name}): {score:.4f}")
    return score

user_prec = evaluate_model(recommend_userCF, "UserCF", k=5)
item_prec = evaluate_model(recommend_itemCF, "ItemCF", k=5)
svd_prec  = evaluate_model(recommend_svd, "SVD", k=5)
