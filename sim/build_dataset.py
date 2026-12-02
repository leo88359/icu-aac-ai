"""產生訓練資料集與 App 用病例庫。

輸出（data/generated/）：
  cases.json           200 個病例（App 隨機抽取用）
  dataset.jsonl        每一筆＝問句（或病人主動按鈕）＋上一輪答案＋病人當下狀態＋多標籤分級答案
  stats.json           資料集統計

資料切分：依「病例」切 train/val/test（70/15/15），避免同一病人同時出現在訓練與測試；
val/test 只使用訓練時沒看過的問句說法，檢驗模型對新說法的泛化能力。

執行：python sim/build_dataset.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulator import DATA, RuleEngine, generate_cases, load_yaml, sample_state  # noqa: E402

OUT = DATA / "generated"
URGENT = {"SENSE_AIRHUNGER", "SENSE_PALP", "SENSE_CHESTPAIN"}
BSCORE = {0: 0, 1: 1, 2: 1, 3: 2}            # 規則加權 → 加分（醫護提問模式）
PI_SCORE = {0: 0, 1: 1, 2: 2, 3: 3}          # 規則加權 → 分數（病人主動模式）
TIMEPOINTS_PER_CASE = 8
CAREGIVER_Q_PER_TIMEPOINT = 6
SEED = 2026


class Builder:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.eng = RuleEngine()
        qb = load_yaml("question_bank.yaml")
        self.intents = {x["id"]: x for x in qb["caregiver_intents"]}
        self.pi = qb["patient_initiated"]
        self.honor = qb["honorifics"]
        self.noise = qb["asr_noise"]
        self.cat_of = {aid: a["category"] for aid, a in self.eng.answers.items()}
        # 問句說法切分：每個意圖最後 20% 保留給 val/test
        self.phr = {}
        for iid, it in self.intents.items():
            p = it["phrasings"]; k = max(1, math.ceil(len(p) * 0.2))
            self.phr[iid] = {"train": p[:-k], "heldout": p[-k:]}

    # ── 問句文字 ──
    def question_text(self, iid: str, split: str) -> str:
        pool = self.phr[iid]["train" if split == "train" else "heldout"]
        q = str(self.rng.choice(pool)).replace("{t}", str(self.rng.choice(self.honor)))
        if self.rng.random() < 0.15:  # 模擬語音辨識錯字
            keys = [k for k in self.noise if k in q]
            if keys:
                k = str(self.rng.choice(keys)); q = q.replace(k, str(self.rng.choice(self.noise[k])), 1)
        return q

    # ── 標註 ──
    def scope_ids(self, spec: dict) -> list[str]:
        cats = set(spec.get("scope", []))
        extra = set(spec.get("extra_scope_ids", []))
        return [a for a in self.eng.ids if self.cat_of[a] in cats or a in extra]

    def label(self, intent: dict, state: dict, ev: dict, prev: str | None, mode: str) -> dict[str, int]:
        g: dict[str, int] = {}
        boost, sup = ev["boost"], ev["suppressed"]
        scope = self.scope_ids(intent)
        if "yn" in intent:  # 是非題：由狀態決定肯定或否定
            yn = intent["yn"]; positive = self.eng._eval(yn["predicate"], state)
            first, second = (yn["pos"], yn["neg"]) if positive else (yn["neg"], yn["pos"])
            for i, a in enumerate(first): g[a] = 3 if i == 0 else 2
            for a in second: g[a] = 1
            return g
        if intent["id"] == "fu_level":  # 程度：依上一輪感受的規則強度
            b = boost.get(prev, 0)
            table = {3: {"LEVEL_SEVERE": 3, "LEVEL_MOD": 2, "LEVEL_WORSE": 2},
                     2: {"LEVEL_MOD": 3, "LEVEL_MILD": 2, "LEVEL_SEVERE": 1},
                     1: {"LEVEL_MOD": 3, "LEVEL_MILD": 2, "LEVEL_SEVERE": 1},
                     0: {"LEVEL_MILD": 3, "LEVEL_BETTER": 2, "LEVEL_MOD": 1}}
            return dict(table[b])
        prior = dict(intent.get("prior") or {})
        if intent["id"] == "fu_body_sense" and prev:
            for a in intent["body_prior"].get(prev, []): prior[a] = prior.get(a, 0) + 1
        for a in scope:
            # 「不適用此病人」（例如經口插管病人沒有氣切口）→ 不顯示、不標註
            # 其餘壓低（禁食、流質飲食…）→ 保留偏好分數，由 App 的規則層排到最後並標示原因
            if sup.get(a) == "不適用此病人":
                continue
            if mode == "patient":
                s = PI_SCORE[boost.get(a, 0)] + prior.get(a, 0)
            elif intent["id"] == "fu_body_sense" and a not in intent["body_prior"].get(prev, []):
                # 追問「某部位是什麼感覺」時，與該部位無關的感受一律 0 分（例：問胸部卻出現口乾、口渴）
                # 唯一例外：危急症狀（吸不到氣、心跳很快、胸痛）在規則強烈指向時給 1 分，App 另有規則置頂
                s = 1 if (a in URGENT and boost.get(a, 0) >= 2) else 0
            else:
                s = 1 + prior.get(a, 0) + BSCORE[boost.get(a, 0)]
            if s > 0: g[a] = min(3, s)
        if mode == "caregiver":  # 安全欄位：危急症狀即使不在問題範圍內也要出現
            for a in URGENT:
                if boost.get(a, 0) >= 3 and a not in g:
                    g[a] = 2
        return g

    def record(self, split, case, t, state, events, ev, mode, intent, question, prev, g):
        return {
            "split": split, "case_id": case["case_id"], "timepoint": t, "mode": mode,
            "intent": intent["id"], "question": question, "prev_answer": prev,
            "state": state, "events": events,
            "labels": g,
            "reasons": {a: [r["text"] for r in ev["reasons"][a]] for a in g if a in ev["reasons"]},
            "suppressed": {a: n for a, n in ev["suppressed"].items()
                           if self.cat_of[a] in intent.get("scope", []) and n != "不適用此病人"},
        }

    @staticmethod
    def top_choice(g: dict[str, int], rng) -> str | None:
        if not g: return None
        best = max(g.values()); c = sorted(a for a, v in g.items() if v == best)
        return str(rng.choice(c))

    def build(self, cases):
        rng = self.rng
        order = rng.permutation(len(cases))
        n_tr, n_va = int(len(cases) * 0.7), int(len(cases) * 0.15)
        split_of = {}
        for rank, idx in enumerate(order):
            split_of[cases[idx]["case_id"]] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")

        main_intents = [i for i in self.intents.values() if "after" not in i]
        w = np.array([3 if i["id"].startswith("ask") else 1.5 for i in main_intents]); w /= w.sum()
        rows = []
        for case in cases:
            split = split_of[case["case_id"]]
            for t in range(TIMEPOINTS_PER_CASE):
                state, events = sample_state(case, rng)
                ev = self.eng.evaluate(state)
                # 醫護提問模式（含多輪追問）
                chosen = rng.choice(len(main_intents), size=CAREGIVER_Q_PER_TIMEPOINT, replace=False, p=w)
                for ci in chosen:
                    it = main_intents[ci]
                    g = self.label(it, state, ev, None, "caregiver")
                    rows.append(self.record(split, case, t, state, events, ev, "caregiver", it,
                                            self.question_text(it["id"], split), None, g))
                    pick = self.top_choice(g, rng)  # 模擬病人點選分數最高的答案
                    for fu in ("fu_body_sense", "fu_level", "fu_eat_food"):
                        f = self.intents[fu]
                        if pick and (pick in f["after"] or self.cat_of[pick] in f["after"]):
                            g2 = self.label(f, state, ev, pick, "caregiver")
                            rows.append(self.record(split, case, t, state, events, ev, "caregiver", f,
                                                    self.question_text(fu, split), pick, g2))
                            break
                # 病人主動模式
                for p in [self.pi[0], self.pi[int(rng.integers(1, len(self.pi)))]]:
                    g = self.label(p, state, ev, None, "patient")
                    rows.append(self.record(split, case, t, state, events, ev, "patient", p, p["text"], None, g))
        return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = generate_cases(200)
    (OUT / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    b = Builder()
    rows = b.build(cases)
    with open(OUT / "dataset.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_lab = [len(r["labels"]) for r in rows]
    stats = {
        "n_cases": len(cases), "n_rows": len(rows),
        "split": dict(Counter(r["split"] for r in rows)),
        "mode": dict(Counter(r["mode"] for r in rows)),
        "intent": dict(Counter(r["intent"] for r in rows)),
        "avg_relevant_answers": round(float(np.mean(n_lab)), 2),
        "rows_with_no_label": int(sum(1 for x in n_lab if x == 0)),
        "rows_with_events": int(sum(1 for r in rows if r["events"])),
        "event_freq": dict(Counter(e for r in rows for e in r["events"]).most_common()),
        "answers_ever_grade3": len({a for r in rows for a, v in r["labels"].items() if v == 3}),
        "answers_never_labeled": sorted(set(b.eng.ids) - {a for r in rows for a in r["labels"]}),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
