import pandas as pd


def temporal_split(
    df: pd.DataFrame,
    val_q: float = 0.8,
    test_q: float = 0.9,
    time_col: str = "timestamp"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hold-out разбиение по времени по квантилям"""
    if not 0 < val_q < test_q < 1:
        raise ValueError(f"Надо 0 < val_q < test_q < 1, val_q={val_q}, test_q={test_q}")
    t_val = df[time_col].quantile(val_q)
    t_test = df[time_col].quantile(test_q)
    train = df[df[time_col] < t_val]
    val = df[(df[time_col] >= t_val) & (df[time_col] < t_test)]
    test = df[df[time_col] >= t_test]
    return train, val, test


def last_n_split(
    df: pd.DataFrame,
    n: int,
    user_col: str = "user_id",
    item_col: str = "item_id",
    time_col: str = "timestamp"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Последние n взаимодействий юзера в test, остальное в train
    Возвращает: train, test
    """
    ordered = df.sort_values([user_col, time_col, item_col])
    rank_from_end = ordered.groupby(user_col).cumcount(ascending=False)
    user_size = ordered.groupby(user_col)[item_col].transform("size")
    is_test = (rank_from_end < n) & (user_size > n)
    return ordered[~is_test], ordered[is_test]


def split_warm_cold(
    history: pd.DataFrame,
    target: pd.DataFrame,
    user_col: str = "user_id"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_warm = target[user_col].isin(history[user_col].unique())
    return target[is_warm], target[~is_warm]


def drop_unknown_items(
    history: pd.DataFrame,
    target: pd.DataFrame,
    item_col: str = "item_id"
) -> pd.DataFrame:
    """Убирает из target фильмы, которых нет в history"""
    return target[target[item_col].isin(history[item_col].unique())]
