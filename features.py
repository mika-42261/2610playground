"""特徴量は関数1つ=1施策。@feature で登録し、configの features に名前を書いてON/OFFする。"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

REGISTRY = {}


def feature(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def build(df, names):
    out = df.copy()
    for n in names:
        out = REGISTRY[n](out)
    return out


@feature("example")
def example(df):
    # df を受け取って列を足し、dfを返す。ここに施策を増やしていく
    return df


@feature("burnout_int")
def burnout_int(df):
    # EDA問い1: 離職率が整数の境目で急に上がる → 4.0〜4.9 を 4 のようにまとめる(元の列は残す)
    df["burnout_int"] = (df["burnout_score"] + 1e-9).astype(int)
    return df


@feature("burnout_step")
def burnout_step(df):
    # burnout_int をカテゴリとして扱う版。線形モデルが整数ごとの段差を表せるようにする
    df["burnout_step"] = (df["burnout_score"] + 1e-9).astype(int).astype(str)
    return df


@feature("eng_perf_key")
def eng_perf_key(df):
    # EDA問い5: 評価の効き方が熱意で変わる → 「熱意(0.1刻み)×業績評価」のグループを作る
    # 例: 熱意6.3・評価2 → 632。target_encode と一緒に使う
    df["_eng_perf"] = (df["engagement_score"] * 10).round().astype(int) * 10 + df["performance_rating"]
    return df


@feature("eng_burn_key")
def eng_burn_key(df):
    # 「熱意×燃え尽き度」(どちらも整数部分)のグループを作る。例: 熱意6.3・燃え尽き度4.1 → 604
    # target_encode と一緒に使う
    e = (df["engagement_score"] + 1e-9).astype(int)
    b = (df["burnout_score"] + 1e-9).astype(int)
    df["_eng_burn"] = e * 100 + b
    return df


@feature("commute_mode_key")
def commute_mode_key(df):
    # 「通勤時間(1分ごと)×勤務形態」のグループを作る。例: 39分・Onsite → "39_Onsite"
    # target_encode と一緒に使う
    df["_commute_mode"] = df["commute_minutes"].astype(str) + "_" + df["work_mode"].astype(str)
    return df


@feature("orig_pred")
def orig_pred(df):
    # 元データ(5,000人)だけで学習したロジスティック回帰の予測確率を列に足す
    # コンペのtrainの正解は使わないので、fold間のリークはない
    # Kaggleでは uditjain13/employee-attrition-and-hr-analytics-2026 をNotebookに追加しておく
    import glob

    import pandas as pd
    from models import make_model

    path = glob.glob("/kaggle/input/**/employee_attrition_hr_2026.csv", recursive=True)
    path = path or glob.glob("/kaggle/input/*/employee_attrition_hr_2026.csv")
    orig = pd.read_csv(path[0])
    cols = [c for c in orig.columns if c not in ("employee_id", "attrition")]
    A, B = orig[cols].copy(), df[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(A[c]):  # bool は数値扱いなのでそのまま
            cat = pd.CategoricalDtype(sorted(set(A[c]) | set(B[c])))
            A[c], B[c] = A[c].astype(cat), B[c].astype(cat)
    m = make_model("logreg", {"C": 0.03, "max_iter": 1000})
    df["orig_pred"] = m.fit(A, orig["attrition"] == "Yes").predict_proba(B)[:, 1]
    return df


@feature("drop_weak")
def drop_weak(df):
    # CatBoostで、シャッフルしてもAUCがほぼ下がらなかった(0.0001以下)6列を外す
    # performance_rating を使う eng_perf_key より後ろに書くこと
    return df.drop(columns=[
        "education_level", "marital_status", "gender",
        "uses_ai_tools_at_work", "performance_rating", "business_travel_days_per_year",
    ])


def target_encode(Xtr, ytr, others, cols, seed=42, n_inner=5):
    """fold内ターゲットエンコーディング。cols = {列名: ならしの強さ}。

    - 学習行: 学習データをさらに分割し、自分を含まない行だけで割合を計算する(リーク防止)
    - others(検証・test): 学習データ全体で計算する
    - ならし: 全体平均の人を「強さ」人ぶん足してから割合を計算する
    """
    Xtr, others = Xtr.copy(), [o.copy() for o in others]
    inner = list(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(Xtr, ytr))

    def enc(key, y, target, s):
        prior = y.mean()
        g = key.to_frame("k").assign(y=y).groupby("k", observed=True)["y"].agg(["sum", "size"])
        rate = (g["sum"] + s * prior) / (g["size"] + s)
        return target.map(rate).astype(float).fillna(prior).values

    for c, s in cols.items():
        col = np.zeros(len(Xtr))
        for a, b in inner:
            col[b] = enc(Xtr[c].iloc[a], ytr[a], Xtr[c].iloc[b], s)
        for o in others:
            o[f"{c}_te"] = enc(Xtr[c], ytr, o[c], s)
        Xtr[f"{c}_te"] = col
    # "_" で始まる列はグループ分け専用。割合に置きかえたらモデルには渡さない
    keys = [c for c in cols if c.startswith("_")]
    Xtr, others = Xtr.drop(columns=keys), [o.drop(columns=keys) for o in others]
    return Xtr, others[0], others[1]
