"""モデルは名前で切り替える。"""


def make_model(name, params):
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)
    if name == "logreg":
        # カテゴリ・bool列はone-hot、数値列は標準化してから学習する
        from sklearn.compose import make_column_selector, make_column_transformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        cat = ["category", "bool"]
        pre = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include=cat)),
            (StandardScaler(), make_column_selector(dtype_exclude=cat)),
            sparse_threshold=0,
        )
        return make_pipeline(pre, LogisticRegression(**params))
    if name == "catboost":
        from catboost import CatBoostClassifier

        class CatBoost(CatBoostClassifier):
            # category型の列を自動でカテゴリとして渡す
            def fit(self, X, y, **kw):
                cat = list(X.select_dtypes("category").columns)
                return super().fit(X, y, cat_features=cat, **kw)

        return CatBoost(**params)
    raise ValueError(f"unknown model: {name}")
