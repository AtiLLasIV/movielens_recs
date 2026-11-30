import numpy as np
import pandas as pd


def precision_at_k(recs: list, relevant: set, k: int) -> float:
    hits = 0
    for item in recs[:k]:
        if item in relevant:
            hits += 1
    return hits / k


def recall_at_k(recs: list, relevant: set, k: int) -> float:
    hits = 0
    for item in recs[:k]:
        if item in relevant:
            hits += 1
    return hits / len(relevant)


def hit_rate_at_k(recs: list, relevant: set, k: int) -> float:
    return float(any(item in relevant for item in recs[:k]))


def mrr_rate_at_k(recs: list, relevant: set, k: int) -> float:
    for pos, item in enumerate(recs[:k], start=1):
        if item in relevant:
            return 1 / pos
    return 0.0


def average_precision_at_k(recs: list, relevant: set, k: int) -> float:
    hits = 0
    score = 0.0
    for pos, item in enumerate(recs[:k], start=1):
        if item in relevant:
            hits += 1
            precision_at_pos = hits / pos
            score += precision_at_pos
    return score / min(len(relevant), k)


def ndcg_at_k(recs: list, relevant: set, k: int) -> float:
    dcg = 0
    for pos, item in enumerate(recs[:k], start=1):
        if item in relevant:
            dcg += 1 / np.log2(pos + 1)
    ideal_dcg = 0
    for pos in range(1, min(len(relevant), k) + 1):
        ideal_dcg += 1 / np.log2(pos + 1)
    return dcg / ideal_dcg


METRICS = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "hit_rate": hit_rate_at_k,
    "map": average_precision_at_k,
    "ndcg": ndcg_at_k,
    "mrr": mrr_rate_at_k,
}


def to_relevant(df: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id") -> dict:
    """Возвращает словарь {user: set правильных айтемов}"""
    return df.groupby(user_col)[item_col].apply(set).to_dict()


def evaluate(recs: dict, relevant: dict, k: int, n_items: int | None = None) -> dict:
    """
    Средние метрики по юзерам из relevant.
    recs: {пользователь: список фильмов по порядку}
    n_items = размер каталога айтемов
    Возвращает словарь с метриками для всех юзеров вместе
    """
    users = list(relevant)
    result = {}
    for name, metric in METRICS.items():
        values = []
        for u in users:
            user_recs = recs.get(u, [])
            values.append(metric(user_recs, relevant[u], k))
        result[name] = float(np.mean(values))
    if n_items is not None:
        was_showed = set()
        for u in users:
            user_recs = recs.get(u, [])
            for item in user_recs[:k]:
                was_showed.add(item)
        result["coverage"] = len(was_showed) / n_items
    return result
