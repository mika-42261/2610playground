"""使い方: python blend.py exp_001 exp_002 ...
OOFのスコアが最良になる重みを求め、submission.csv を作る。"""
import sys
import numpy as np
import pandas as pd
import yaml

from metrics import score, higher_is_better


def main(exp_ids):
    cfg = yaml.safe_load(open(f"configs/{exp_ids[0]}.yaml"))
    train = pd.read_csv(cfg["train_path"])
    test = pd.read_csv(cfg["test_path"])
    y = train[cfg["target"]]
    if not pd.api.types.is_numeric_dtype(y):
        y = y == cfg["positive"]
    y = y.astype(int).values

    O = np.column_stack([np.load(f"outputs/{e}/oof.npy") for e in exp_ids])
    T = np.column_stack([np.load(f"outputs/{e}/test.npy") for e in exp_ids])
    n = len(exp_ids)

    sign = -1 if higher_is_better(cfg["metric"]) else 1
    # AUCは重みをごくわずかに動かしても変わらず、勾配を使う最適化は初期値で止まってしまう。
    # そこで、一番良いモデルから始めて「重みを少し移して良くなれば採用」を刻みを細かくしながら繰り返す。
    f = lambda w: sign * score(cfg["metric"], y, O @ w)
    w = np.eye(n)[np.argmin([f(e) for e in np.eye(n)])]
    best = f(w)
    for step in (0.2, 0.05, 0.01):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                for j in range(n):
                    d = min(step, w[i])
                    if i == j or d < 1e-9:
                        continue
                    c = w.copy()
                    c[i] -= d
                    c[j] += d
                    v = f(c)
                    if v < best - 1e-7:
                        w, best, improved = c, v, True
    print("weights:", dict(zip(exp_ids, w.round(3))), "| OOF", round(sign * best, 5))

    # 提出形式: id,attrition(確率)
    sub = pd.DataFrame({cfg["id_col"]: test[cfg["id_col"]], cfg["target"]: T @ w})
    sub.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
