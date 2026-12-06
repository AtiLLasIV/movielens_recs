import numpy as np
import pandas as pd
from scipy import sparse


def build_matrix(
    history: pd.DataFrame, user_col: str = "user_id", item_col: str = "item_id"
) -> tuple[sparse.csr_matrix, dict, list]:
    """Возвращает X, словарь {user_id: номер строки}, список [item_id по номеру столбца]"""
    user_codes, users = pd.factorize(history[user_col])
    item_codes, items = pd.factorize(history[item_col])
    data = np.ones(len(history), dtype=np.float32)
    X = sparse.csr_matrix((data, (user_codes, item_codes)), shape=(len(users), len(items)))
    user_to_row = {user: row for row, user in enumerate(users)}
    return X, user_to_row, list(items)
