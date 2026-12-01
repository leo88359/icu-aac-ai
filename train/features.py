"""把一筆資料轉成模型輸入：文字＋結構化臨床特徵＋標註向量。

訓練（Python）與 App（JavaScript）必須用完全相同的特徵順序與正規化，
因此 build_spec() 會輸出 feature_spec.json，App 端直接讀取。

消融實驗的三種設定（FEATURE_SETS）：
  text_only  只看問句（＋上一輪答案）
  text_dept  問句＋科別（重現論文 2022 的設計）
  text_full  問句＋完整臨床資料（基本資料、生命徵象、呼吸器、護理事件）
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ── 答案 ──
_ab = yaml.safe_load((DATA / "answer_bank.yaml").read_text(encoding="utf-8"))
ANSWERS = [{**x, "category": c} for c, v in _ab["answers"].items() for x in v]
ANSWER_IDS = [a["id"] for a in ANSWERS]
AID2IDX = {a: i for i, a in enumerate(ANSWER_IDS)}
LABEL_OF = {a["id"]: a["label"] for a in ANSWERS}

# ── 結構化特徵定義 ──
NUMERIC = ["age", "days_intubated", "post_op_day", "days_in_icu", "fio2", "peep",
           "hr", "d_hr", "spo2", "d_spo2", "rr", "sbp", "map", "temp", "d_temp",
           "ppeak", "d_ppeak", "vt", "min_since_suction", "min_since_turn",
           "min_since_analgesic", "cpot", "rass", "hours_since_void", "days_since_bm"]
CATEGORICAL = {
    "department": ["胸腔內科", "心臟內科", "腸胃內科", "腎臟科", "神經內科", "感染科",
                   "一般外科", "心臟外科", "胸腔外科", "神經外科", "整形外科", "骨科"],
    "sex": ["M", "F"],
    "airway": ["ett", "trach"],
    "diet_order": ["NPO", "tube_feeding", "clear_liquid", "full_liquid", "soft", "regular"],
    "surgery_site": ["none", "abdomen", "chest", "cardiac", "neuro", "ortho", "skin_flap"],
    "vent_mode": ["VC-AC", "PC-AC", "PSV", "CPAP", "T-piece", "trach_collar"],
    "vent_alarm": ["none", "high_pressure", "low_vt", "high_rr", "apnea", "disconnect"],
    "secretion": ["none", "small", "moderate", "copious"],
}
BOOLEAN = ["has_foley", "restrained", "family_visited_today",
           "st_change", "abd_distension", "vomiting", "scratching"]

FEATURE_SETS = {
    "text_only": [],
    "text_dept": ["department"],
    "text_full": ["*"],
}


def feature_names() -> list[str]:
    names = []
    for k in NUMERIC:
        names += [k, f"{k}__missing"]
    for k, vals in CATEGORICAL.items():
        names += [f"{k}={v}" for v in vals]
    names += BOOLEAN
    names += ["hour_sin", "hour_cos"]
    return names


FEATURE_NAMES = feature_names()


def build_spec(train_rows: list[dict]) -> dict:
    """用訓練集計算數值特徵的平均與標準差（App 端用同一組數字正規化）"""
    stats = {}
    for k in NUMERIC:
        vals = [r["state"][k] for r in train_rows if r["state"].get(k) is not None]
        mu, sd = float(np.mean(vals)), float(np.std(vals)) or 1.0
        stats[k] = [round(mu, 4), round(sd, 4)]
    return {"numeric": NUMERIC, "numeric_stats": stats, "categorical": CATEGORICAL,
            "boolean": BOOLEAN, "feature_names": FEATURE_NAMES, "answer_ids": ANSWER_IDS,
            "feature_sets": FEATURE_SETS}


def feature_mask(feature_set: str) -> np.ndarray:
    """消融用：只保留該設定允許的特徵，其餘設為 0"""
    keep = FEATURE_SETS[feature_set]
    m = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    if "*" in keep:
        m[:] = 1
    else:
        for i, n in enumerate(FEATURE_NAMES):
            if n.split("=")[0] in keep:
                m[i] = 1
    return m


def state_to_vector(state: dict, spec: dict) -> np.ndarray:
    v = []
    for k in NUMERIC:
        x = state.get(k)
        if x is None:
            v += [0.0, 1.0]
        else:
            mu, sd = spec["numeric_stats"][k]
            v += [(float(x) - mu) / sd, 0.0]
    for k, vals in CATEGORICAL.items():
        v += [1.0 if state.get(k) == val else 0.0 for val in vals]
    v += [1.0 if state.get(k) else 0.0 for k in BOOLEAN]
    h = state.get("hour_of_day", 12)
    v += [math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)]
    return np.asarray(v, dtype=np.float32)


def row_text(row: dict) -> str:
    """模型的文字輸入：問句（或病人主動按鈕）＋上一輪答案"""
    t = row["question"]
    if row.get("prev_answer"):
        t += f"［上一輪：{LABEL_OF[row['prev_answer']]}］"
    return t


def row_target(row: dict) -> np.ndarray:
    y = np.zeros(len(ANSWER_IDS), dtype=np.float32)
    for a, g in row["labels"].items():
        y[AID2IDX[a]] = g
    return y


def availability(state: dict) -> np.ndarray:
    """App 規則層：不適用此病人的答案不顯示（例如經口插管病人沒有氣切口）"""
    req = {
        "has_surgical_wound": state["surgery_site"] != "none",
        "airway_trach": state["airway"] == "trach",
        "airway_ett": state["airway"] == "ett",
        "has_foley": bool(state["has_foley"]),
        "restrained": bool(state["restrained"]),
    }
    return np.array([req.get(a.get("requires"), True) for a in ANSWERS], dtype=bool)


def suppressed_vector(row: dict) -> np.ndarray:
    s = np.zeros(len(ANSWER_IDS), dtype=bool)
    for a in row.get("suppressed", {}):
        s[AID2IDX[a]] = True
    return s


def load_rows(path: Path | None = None) -> list[dict]:
    path = path or DATA / "generated" / "dataset.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]
