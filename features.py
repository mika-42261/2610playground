"""特徴量は関数1つ=1施策。@feature で登録し、configの features に名前を書いてON/OFFする。"""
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
