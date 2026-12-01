"""ICU 病例與病人狀態模擬器。

流程：
  1. generate_cases()   依 case_templates.yaml 產生病例（靜態資料＋生理基準值）
  2. sample_state()     在某個時間點產生病人「當下」的完整狀態（含隨機臨床事件）
  3. RuleEngine         依 clinical_rules.yaml 計算每個答案的加權、壓低與理由
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

DATA = Path(__file__).resolve().parent.parent / "data"


def load_yaml(name: str):
    return yaml.safe_load((DATA / name).read_text(encoding="utf-8"))


def _pick(rng: np.random.Generator, weights: dict):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


AIRWAY_TEXT = {"ett": "經口氣管內管插管", "trach": "氣切管使用"}
SECRETION_TEXT = {"none": "幾乎沒有", "small": "少量", "moderate": "中等量", "copious": "大量"}
SEX_TEXT = {"M": "男", "F": "女"}

# ───────────────────────── 1. 病例 ─────────────────────────

def generate_cases(n: int = 200, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    templates = load_yaml("case_templates.yaml")["templates"]
    cases = []
    for i in range(n):
        t = templates[i % len(templates)]  # 平均分配各類病例
        airway = _pick(rng, t["airway"])
        surgery = t.get("surgery_site", "none")
        days_int = int(rng.integers(1, 6)) if airway == "ett" else int(rng.integers(7, 40))
        post_op = int(rng.integers(1, 5)) if surgery != "none" else None
        c = {
            "case_id": f"C{i:03d}",
            "template": t["id"],
            "department": t["department"],
            "diagnosis": str(rng.choice(t["diagnosis"])),
            "age": int(rng.integers(*t["age"])),
            "sex": str(rng.choice(["M", "F"])),
            "airway": airway,
            "days_intubated": days_int,
            "diet_order": _pick(rng, t["diet"]),
            "surgery_site": surgery,
            "post_op_day": post_op,
            "has_foley": bool(rng.random() < 0.85),
            "restrained": bool(rng.random() < (0.35 if airway == "ett" else 0.1)),
            "days_in_icu": days_int + int(rng.integers(0, 3)) if airway == "ett" else int(rng.integers(3, 20)),
            "vent_mode": _pick(rng, t["vent_mode"]),
            "fio2": round(float(rng.uniform(*t["fio2"])), 2),
            "peep": int(rng.integers(t["peep"][0], t["peep"][1] + 1)),
            "secretion": _pick(rng, t["secretion"]),
            "baseline": {k: [float(v[0]), float(v[1])] for k, v in t["vitals"].items()},
            "events": t["events"],
        }
        if c["vent_mode"] in ("trach_collar",) and airway != "trach":
            c["vent_mode"] = "PSV"
        c["narrative"] = t["narrative"].format(
            age=c["age"], sex=SEX_TEXT[c["sex"]], diagnosis=c["diagnosis"],
            airway_text=AIRWAY_TEXT[airway], days_intubated=days_int,
            secretion_text=SECRETION_TEXT[c["secretion"]], vent_mode=c["vent_mode"],
            fio2=c["fio2"], peep=c["peep"], post_op_day=post_op,
            foley_text="是" if c["has_foley"] else "否",
        )
        diet_text = {"NPO": "禁食", "tube_feeding": "管灌飲食", "clear_liquid": "清流質飲食",
                     "full_liquid": "全流質飲食", "soft": "軟質飲食", "regular": "一般飲食"}[c["diet_order"]]
        c["narrative"] += f"目前{diet_text}。"
        cases.append(c)
    return cases


# ───────────────────────── 2. 當下狀態 ─────────────────────────

# 所有病人都可能發生的一般事件（相對權重）
GENERAL_EVENTS = {"turn_due": 2, "void_due": 1, "constipation": 1, "pain_flare": 1,
                  "secretion_buildup": 1, "agitation": 0.5, "desat": 0.5}


def _apply_event(s: dict, ev: str, rng: np.random.Generator):
    u = rng.uniform
    if ev == "desat":
        drop = u(4, 9); s["spo2"] -= drop; s["d_spo2"] = -round(drop)
    elif ev == "high_pressure":
        s["vent_alarm"] = "high_pressure"; inc = u(5, 12); s["ppeak"] += inc; s["d_ppeak"] = round(inc)
    elif ev == "secretion_buildup":
        s["secretion"] = str(rng.choice(["moderate", "copious"])); s["min_since_suction"] = int(u(130, 300))
    elif ev == "tachypnea":
        s["rr"] = u(28, 38)
        if s["vent_mode"] in ("PSV", "CPAP"): s["vent_alarm"] = "high_rr"
    elif ev == "low_vt":
        s["vent_alarm"] = "low_vt"; s["vt"] = u(220, 295)
    elif ev == "fever":
        s["temp"] = u(38.4, 39.5); s["d_temp"] = round(u(0.1, 0.5), 1)
    elif ev == "chills":
        s["temp"] = u(38.4, 39.3); s["d_temp"] = round(u(0.8, 1.3), 1)
    elif ev == "hypothermia":
        s["temp"] = u(35.3, 35.9)
    elif ev == "tachycardia":
        s["hr"] = u(120, 148); s["d_hr"] = round(u(15, 30))
    elif ev == "hypotension":
        s["sbp"] = u(76, 89)
    elif ev in ("pain_flare", "headache"):
        s["cpot"] = int(rng.integers(3, 7))
    elif ev == "analgesic_wearoff":
        if s["post_op_day"] is not None:
            s["min_since_analgesic"] = int(u(250, 420)); s["cpot"] = max(s["cpot"], int(rng.integers(2, 5)))
    elif ev == "turn_due":
        s["min_since_turn"] = int(u(130, 240))
    elif ev == "constipation":
        s["days_since_bm"] = int(rng.integers(3, 6))
    elif ev == "void_due":
        if not s["has_foley"]: s["hours_since_void"] = round(u(4, 8), 1)
    elif ev == "agitation":
        s["rass"] = 1; s["hr"] += u(5, 15)
    elif ev == "abd_distension":
        s["abd_distension"] = True
    elif ev == "nausea":
        s["vomiting"] = True
    elif ev == "itch":
        s["scratching"] = True
    elif ev == "chest_tightness":
        s["st_change"] = True


def sample_state(case: dict, rng: np.random.Generator, hour: int | None = None,
                 n_events: int | None = None) -> tuple[dict, list[str]]:
    b = case["baseline"]
    g = lambda k: rng.normal(b[k][0], b[k][1] * 0.5)
    s = {k: case[k] for k in ("department", "diagnosis", "age", "sex", "airway", "days_intubated",
                               "diet_order", "surgery_site", "post_op_day", "has_foley", "restrained",
                               "days_in_icu", "vent_mode", "fio2", "peep", "secretion")}
    s.update(
        hr=g("hr"), spo2=min(100.0, g("spo2")), rr=g("rr"), sbp=g("sbp"), temp=g("temp"),
        d_spo2=int(rng.integers(-2, 3)), d_hr=int(rng.integers(-5, 6)),
        d_temp=round(float(rng.uniform(-0.2, 0.2)), 1), d_ppeak=int(rng.integers(-2, 3)),
        ppeak=float(rng.uniform(18, 28)) + (0 if s["vent_mode"] in ("PSV", "CPAP") else 4),
        vt=float(rng.uniform(380, 520)), vent_alarm="none",
        min_since_suction=int(rng.integers(10, 110)), min_since_turn=int(rng.integers(10, 110)),
        min_since_analgesic=int(rng.integers(30, 230)), cpot=int(rng.integers(0, 3)),
        rass=int(rng.choice([-1, 0, 0, 0])), cam_icu="negative",
        hours_since_void=None if s["has_foley"] else round(float(rng.uniform(0.5, 3.5)), 1),
        days_since_bm=int(rng.integers(0, 3)),
        hour_of_day=int(hour if hour is not None else rng.integers(0, 24)),
        family_visited_today=bool(rng.random() < 0.55),
        st_change=False, abd_distension=False, vomiting=False, scratching=False,
    )
    if s["vent_mode"] in ("T-piece", "trach_collar"):
        s["ppeak"] = None; s["vt"] = None; s["peep"] = 0; s["d_ppeak"] = 0
    # 事件
    k = n_events if n_events is not None else int(rng.choice([0, 1, 1, 2, 2, 3]))
    weights = dict(GENERAL_EVENTS)
    for e, w in case["events"].items():
        weights[e] = weights.get(e, 0) + w * 2
    events = []
    for _ in range(k):
        e = _pick(rng, {x: w for x, w in weights.items() if x not in events})
        if s["ppeak"] is None and e in ("high_pressure", "low_vt"):
            continue
        events.append(e); _apply_event(s, e, rng)
    # 衍生值與四捨五入
    s["map"] = round(s["sbp"] * 0.68 + 8)
    for key, nd in (("hr", 0), ("spo2", 0), ("rr", 0), ("sbp", 0), ("temp", 1), ("ppeak", 0), ("vt", 0)):
        if s[key] is not None:
            s[key] = round(float(s[key]), nd) if nd else int(round(float(s[key])))
    s["spo2"] = max(70, min(100, s["spo2"]))
    return s, events


# ───────────────────────── 3. 規則引擎 ─────────────────────────

class RuleEngine:
    def __init__(self):
        self.rules = load_yaml("clinical_rules.yaml")["rules"]
        ab = load_yaml("answer_bank.yaml")
        self.answers = {x["id"]: {**x, "category": c} for c, v in ab["answers"].items() for x in v}
        self.ids = list(self.answers)

    @staticmethod
    def _eval(expr: str, state: dict) -> bool:
        env = dict(state)
        try:
            return bool(eval(expr, {"__builtins__": {}}, env))
        except TypeError:  # 例如 ppeak=None 的比較
            return False

    def fire(self, state: dict) -> list[dict]:
        return [r for r in self.rules if self._eval(r["when"], state)]

    def available(self, aid: str, state: dict) -> bool:
        req = self.answers[aid].get("requires")
        return {
            None: True,
            "has_surgical_wound": state["surgery_site"] != "none",
            "airway_trach": state["airway"] == "trach",
            "airway_ett": state["airway"] == "ett",
            "has_foley": state["has_foley"],
            "restrained": state["restrained"],
        }[req]

    def evaluate(self, state: dict) -> dict:
        """回傳 boost[id]＝合併後的加權（0–3）、reasons[id]、suppressed[id]＝原因"""
        boost, count, reasons, suppressed = {}, {}, {}, {}
        for r in self.fire(state):
            reason = r["reason"].format_map(_SafeDict(state))
            for aid, w in r.get("boost", {}).items():
                boost[aid] = max(boost.get(aid, 0), w)
                count[aid] = count.get(aid, 0) + 1
                reasons.setdefault(aid, []).append({"rule": r["id"], "text": reason})
            sp = r.get("suppress")
            if sp:
                for aid, a in self.answers.items():
                    hit = (a["category"] == sp.get("all_category")) or (aid in sp.get("ids", []))
                    if "food_texture_not" in sp and a["category"] == "FOOD" and a.get("texture"):
                        hit = hit or a["texture"] not in sp["food_texture_not"]
                    if hit:
                        suppressed[aid] = sp["note"]
        for aid in boost:  # 兩條以上規則同時指向同一答案 → 加 1
            if count[aid] >= 2:
                boost[aid] = min(3, boost[aid] + 1)
        for aid in self.ids:
            if not self.available(aid, state):
                suppressed[aid] = "不適用此病人"
        return {"boost": boost, "reasons": reasons, "suppressed": suppressed}


class _SafeDict(dict):
    def __missing__(self, k):
        return "?"
