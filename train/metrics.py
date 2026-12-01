"""評估指標（對應論文的 MAP / MRR，再加上 Top-3 命中率、nDCG@5 與危急症狀召回率）。

評估的是「App 實際呈現的排序」：
  1. 模型分數排序
  2. 規則層：不適用此病人的答案移除；壓低的答案（禁食時的食物等）排到最後
相關答案的定義：標註分級 ≥ 2（「可能」或「非常可能」想說）。
"""
from __future__ import annotations

import numpy as np

from features import ANSWER_IDS

URGENT_IDX = [ANSWER_IDS.index(a) for a in ("SENSE_AIRHUNGER", "SENSE_PALP", "SENSE_CHESTPAIN")]


def app_ranking(scores: np.ndarray, avail: np.ndarray, suppressed: np.ndarray) -> np.ndarray:
    s = scores.astype(np.float64).copy()
    s[suppressed] -= 1e6
    s[~avail] = -np.inf
    return np.argsort(-s, kind="stable")


def evaluate(scores, targets, avails, supps, rel_threshold: int = 2) -> dict:
    ap, rr, top3, ndcg, urg = [], [], [], [], []
    for sc, y, av, sp in zip(scores, targets, avails, supps):
        order = app_ranking(sc, av, sp)
        rel = (y >= rel_threshold)
        if rel.any():
            hits = rel[order]
            cum = np.cumsum(hits)
            pos = np.nonzero(hits)[0]
            ap.append(float(np.mean(cum[pos] / (pos + 1))))
            rr.append(1.0 / (pos[0] + 1))
            top3.append(float(hits[:3].any()))
        gains = (2.0 ** y - 1)
        dcg = float(np.sum(gains[order[:5]] / np.log2(np.arange(2, 7))))
        ideal = np.sort(gains)[::-1][:5]
        idcg = float(np.sum(ideal / np.log2(np.arange(2, 2 + len(ideal)))))
        if idcg > 0:
            ndcg.append(dcg / idcg)
        for u in URGENT_IDX:  # 危急症狀（分級 ≥2）是否出現在前 3 名
            if y[u] >= 2:
                urg.append(float(u in order[:3]))
    return {
        "MAP": round(float(np.mean(ap)), 4), "MRR": round(float(np.mean(rr)), 4),
        "Top3": round(float(np.mean(top3)), 4), "nDCG@5": round(float(np.mean(ndcg)), 4),
        "UrgentRecall@3": round(float(np.mean(urg)), 4) if urg else None,
        "n": len(scores), "n_urgent": len(urg),
    }
