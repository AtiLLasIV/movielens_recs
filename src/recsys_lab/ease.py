import numpy as np
import pandas as pd

from recsys_lab.matrix import build_matrix

class EASERecommender:

    def __init__(self, reg: float):
        self.reg = reg

    def __str__(self):
        return f"EASE (reg={self.reg})"

    def fit(self, history:pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> "EASERecommender":
        self.X, self.user_to_row, self.items = build_matrix(history, user_col, item_col)
        gram = (self.X.T @ self.X).toarray().astype(np.float64)
        gram[np.diag_indices_from(gram)] += self.reg
        P = np.linalg.inv(gram)
        self.B = -P / np.diag(P)
        np.fill_diagonal(self.B, 0)
        return self

    def recommend(self, users, k: int) -> dict:
        recs = {}
        for u in users:
            row = self.user_to_row.get(u)
            if row is None:
                recs[u] = []
                continue
            history_vec = self.X[row]
            scores = np.asarray(history_vec @ self.B).ravel()
            scores[history_vec.indices] = -np.inf
            top = np.argpartition(scores, -k)[-k:]
            top = top[np.argsort(-scores[top])]
            recs[u] = [self.items[i] for i in top if np.isfinite(scores[i])]
        return recs
