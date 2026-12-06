import numpy as np
import pandas as pd
from scipy import sparse

from recsys_lab.matrix import build_matrix


class ItemKNNRecommender:
    """Косинусная близость по совместным просмотрам"""

    def __init__(self, n_neighbors: int = 50):
        self.n_neighbors = n_neighbors

    def __str__(self):
        return f"Item-KNN (k={self.n_neighbors})"

    def fit(self, history: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> "ItemKNNRecommender":
        self.X, self.user_to_row, self.items = build_matrix(history, user_col, item_col)
        norms = np.sqrt(np.asarray(self.X.sum(axis=0)).ravel())
        X_norm = self.X @ sparse.diags(1 / norms)
        sim = (X_norm.T @ X_norm).toarray()
        np.fill_diagonal(sim, 0)

        k = min(self.n_neighbors, sim.shape[1] - 1)
        weakest = np.argpartition(sim, -k, axis=1)[:, :-k]
        np.put_along_axis(sim, weakest, 0, axis=1)

        self.sim = sim
        return self

    def recommend(self, users, k: int) -> dict:
        recs = {}
        for u in users:
            row = self.user_to_row.get(u)
            if row is None:
                recs[u] = []
                continue
            history_vec = self.X[row]
            scores = np.asarray(history_vec @ self.sim).ravel()
            scores[history_vec.indices] = -np.inf
            top = np.argpartition(scores, -k)[-k:]
            top = top[np.argsort(-scores[top])]
            recs[u] = [self.items[i] for i in top if np.isfinite(scores[i])]
        return recs
