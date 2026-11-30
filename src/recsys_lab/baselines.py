import numpy as np
import pandas as pd


def seen_items(history: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> dict:
    return history.groupby(user_col)[item_col].apply(set).to_dict()


class PopularRecommender:
    def __str__(self):
        return "popular"

    def fit(self, history: pd.DataFrame, item_col: str = "item_id") -> "PopularRecommender":
        counts = history[item_col].value_counts()
        self.ranking = counts.index.tolist()
        return self

    def recommend(self, users, seen: dict, k: int) -> dict:
        recs = {}
        for u in users:
            user_seen = seen.get(u, set())
            top = []
            for item in self.ranking:
                if item not in user_seen:
                    top.append(item)
                    if len(top) == k:
                        break
            recs[u] = top
        return recs


class RandomRecommender:
    def __str__(self):
        return "random"

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def fit(self, history: pd.DataFrame, item_col: str = "item_id") -> "RandomRecommender":
        self.items = history[item_col].unique()
        return self

    def recommend(self, users, seen: dict, k: int) -> dict:
        recs = {}
        for u in users:
            user_seen = seen.get(u, set())
            candidates = [item for item in self.items if item not in user_seen]
            recs[u] = self.rng.choice(candidates, size=k, replace=False).tolist()
        return recs
