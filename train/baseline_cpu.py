"""CPU 快速基準：字元 n-gram TF-IDF ＋臨床特徵 → 多層感知器（scikit-learn）。

用途：
  1. 不需 GPU，幾分鐘內驗證整條流程（資料 → 特徵 → 消融 → 指標）是否合理
  2. 作為 Colab 上 Transformer 模型的對照組

執行：python train/baseline_cpu.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (ROOT, availability, build_spec, feature_mask, load_rows, row_target,  # noqa: E402
                      row_text, state_to_vector, suppressed_vector)
from metrics import evaluate  # noqa: E402


def main():
    rows = load_rows()
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    spec = build_spec(by["train"])
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    tfidf.fit([row_text(r) for r in by["train"]])

    def mats(rs):
        T = tfidf.transform([row_text(r) for r in rs])
        F = np.stack([state_to_vector(r["state"], spec) for r in rs])
        Y = np.stack([row_target(r) for r in rs])
        A = np.stack([availability(r["state"]) for r in rs])
        S = np.stack([suppressed_vector(r) for r in rs])
        return T, F, Y, A, S

    tr, te = mats(by["train"]), mats(by["test"])
    test_modes = np.array([r["mode"] for r in by["test"]])
    test_yn = np.array([r["intent"].startswith("yn_") for r in by["test"]])
    results = {}
    for fs in ("text_only", "text_dept", "text_full"):
        m = feature_mask(fs)
        Xtr = sparse.hstack([tr[0], sparse.csr_matrix(tr[1] * m)]).tocsr()
        Xte = sparse.hstack([te[0], sparse.csr_matrix(te[1] * m)]).tocsr()
        t0 = time.time()
        model = MLPRegressor(hidden_layer_sizes=(256,), max_iter=40, early_stopping=True,
                             random_state=0, learning_rate_init=1e-3)
        model.fit(Xtr, tr[2])
        P = model.predict(Xte)
        res = {"all": evaluate(P, te[2], te[3], te[4])}
        for name, sel in (("caregiver", test_modes == "caregiver"), ("patient", test_modes == "patient"),
                          ("yes_no", test_yn)):
            res[name] = evaluate(P[sel], te[2][sel], te[3][sel], te[4][sel])
        res["train_sec"] = round(time.time() - t0, 1)
        results[fs] = res
        print(fs, json.dumps(res, ensure_ascii=False))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "baseline_cpu.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
