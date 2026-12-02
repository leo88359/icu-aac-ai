"""可解釋性分析：用 App 實際載入的 int8 ONNX 模型，回答「AI 為什麼這樣排序」。

產出 assets/explain/*.png（zh 與 en 兩版）與 results/explain.json：
  1_sweeps     反事實掃描：只改一個臨床數值，看答案名次怎麼變（模型學到的「門檻」）
  2_rules      規則權重 vs 模型學到的效果：規則表裡越重要的規則，模型是否也學得越強
  3_occlusion  遮蔽分析：拿掉某一類臨床資料，各答案分數掉多少（模型在看哪些資料）
  4_followup   多輪追問：同一句「那裡怎麼了？」，上一輪部位不同 → 選項不同
執行：python tools/explain.py
"""
from __future__ import annotations
import copy, json
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from explain_lib import ROOT, Model, SPEC, ANSWER_IDS, AID2IDX, LABEL_OF, load_rows, state_to_vector
from simulator import RuleEngine
from features import ANSWERS, FEATURE_NAMES

OUT = ROOT / "assets" / "explain"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
CAT = {a["id"]: a["category"] for a in ANSWERS}
IN_CAT = {c: [AID2IDX[a["id"]] for a in ANSWERS if a["category"] == c] for c in {a["category"] for a in ANSWERS}}
QB = yaml.safe_load((ROOT / "data" / "question_bank.yaml").read_text(encoding="utf-8"))
SCOPE = {i["id"]: i["scope"] for i in QB["caregiver_intents"]}
EN = {"SENSE_SOB": "Short of breath", "SENSE_AIRHUNGER": "Can't get air", "SENSE_ITCH": "Itchy",
      "SENSE_HOT": "Hot", "SENSE_COLD": "Cold", "SENSE_THIRSTY": "Thirsty", "NEED_TURN": "Turn me",
      "NEED_SUCTION": "Suction", "NEED_ANALGESIC": "Pain medicine", "NEED_FAN": "Fan", "SENSE_PAIN": "Pain",
      "SENSE_TIGHT": "Tight", "SENSE_CHESTPAIN": "Chest pain", "SENSE_PALP": "Palpitations",
      "SENSE_SPUTUM": "Sputum", "SENSE_DRYMOUTH": "Dry mouth", "SENSE_TUBE": "Tube discomfort",
      "SENSE_BLOAT": "Bloated", "SENSE_NAUSEA": "Nauseous", "SENSE_HUNGRY": "Hungry", "SENSE_NUMB": "Numb",
      "SENSE_SORE": "Sore", "SENSE_DIZZY": "Dizzy", "SENSE_TIRED": "Tired", "SENSE_NOSLEEP": "Can't sleep",
      "SENSE_WEAK": "Weak", "SENSE_OK": "OK", "NEED_BLANKET": "Blanket", "NEED_MOISTEN": "Moisten mouth",
      "NEED_UNRESTRAIN": "Untie hands", "PERSON_FAMILY": "Family", "NEED_STOOL": "Bowel movement",
      "NEED_URINE": "Urinate", "BODY_ABD": "Abdomen", "BODY_BREATH": "Breathing", "NEED_WHENTUBE": "When tube out?",
      "SOCIAL_ANXIOUS": "Anxious", "SOCIAL_SCARED": "Scared", "NEED_LIGHTOFF": "Lights off",
      "BODY_CHEST": "Chest", "BODY_THROAT": "Throat", "BODY_LEG_L": "Left leg", "NEED_SCRATCH": "Scratch",
      "NEED_HOME": "Go home", "NEED_BEDUP": "Raise bed", "NEED_WRITE": "Write", "NEED_NOBLANKET": "Remove blanket", "SOCIAL_LONELY": "Lonely", "NEED_ORALCARE": "Oral care", "BODY_BACK": "Back", "NEED_SLEEP": "Sleep", "NEED_QUIET": "Quiet", "NEED_CONDITION": "My condition", "BODY_HEAD": "Head", "BODY_WOUND": "Wound", "NEED_DIAPER": "Diaper", "NEED_EAT": "Eat", "NEED_GLASSES": "Glasses", "PERSON_RT": "RT"}
T = {  # 圖表文字（zh / en）
    "zh": {"rank": "在選項中的名次（1 = 第一個）", "avg": "（40 位病人平均）", "thr": "規則門檻",
           "s1": "反事實掃描：只改變一個臨床數值，其餘不變", "q_feel": "問：「你現在覺得怎麼樣？」",
           "q_need": "問：「需要什麼幫忙嗎？」", "spo2": "SpO₂ (%)", "temp": "體溫 (°C)",
           "turn": "距上次翻身（分鐘）", "cpot": "CPOT 疼痛分數",
           "s2": "規則表的權重 vs 模型自己學到的效果（測試集）", "w": "規則權重",
           "lift": "規則成立時，該答案在同類選項中往前移（百分位）", "s3": "遮蔽分析：拿掉一類資料後，答案分數下降多少",
           "s3c": "（數字 = 分數下降量；紅＝靠這類資料提高此答案，藍＝這類資料反而壓低此答案）",
           "groups": ["科別・診斷", "基本資料", "生命徵象", "呼吸器", "護理事件・量表", "時間"],
           "s4": "多輪追問：同一句「那裡怎麼了？」，上一輪部位不同，選項就不同", "prev": "上一輪：",
           "prob": "模型信心（範圍內 softmax）", "lab": lambda a: LABEL_OF[a]},
    "en": {"rank": "Rank among options (1 = first)", "avg": " (mean of 40 patients)", "thr": "rule threshold",
           "s1": "Counterfactual sweep: change one clinical value, keep everything else", "q_feel": 'Q: "How do you feel now?"',
           "q_need": 'Q: "What do you need?"', "spo2": "SpO₂ (%)", "temp": "Temperature (°C)",
           "turn": "Minutes since last turn", "cpot": "CPOT pain score",
           "s2": "Rule weight in the rule table vs. effect the model learned (test set)", "w": "rule weight",
           "lift": "Moved up within its category when the rule fires (percentile pts)", "s3": "Occlusion: score drop when one data group is removed",
           "s3c": "(value = score drop; red = this group pushes the answer up, blue = pushes it down)",
           "groups": ["Department/Dx", "Demographics", "Vital signs", "Ventilator", "Nursing events/scales", "Time"],
           "s4": 'Multi-turn: the same follow-up "What\'s wrong there?" gives different options by previous answer',
           "prev": "Previous: ", "prob": "Model confidence (softmax within scope)", "lab": lambda a: EN.get(a, a)},
}
BODY_EN = {"BODY_CHEST": "Chest", "BODY_THROAT": "Throat", "BODY_ABD": "Abdomen", "BODY_LEG_L": "Left leg"}

NEUTRAL = dict(spo2=97, d_spo2=0, rr=18, vent_alarm="none", d_ppeak=0, vt=450, fio2=0.35, hr=85, map=80,
               sbp=120, temp=36.8, d_temp=0.0, st_change=False, cpot=0, min_since_analgesic=60,
               abd_distension=False, vomiting=False, min_since_turn=30, restrained=False, scratching=False,
               rass=0, hour_of_day=10, secretion="small", min_since_suction=30, family_visited_today=True,
               days_since_bm=1, hours_since_void=None)


def base_states(n=40):
    rows = load_rows("test", "caregiver")
    seen, out = set(), []
    for r in rows:
        if r["case_id"] in seen: continue
        seen.add(r["case_id"]); s = {**r["state"], **NEUTRAL}
        if s["surgery_site"] != "none": continue  # 避免術後規則干擾掃描
        out.append(s)
        if len(out) == n: break
    return out


def within_rank(sc, aid, cat):
    idx = np.array(IN_CAT[cat]); order = idx[np.argsort(-sc[idx])]
    return int(np.where(order == AID2IDX[aid])[0][0]) + 1


def sweeps(m):
    bases = base_states()
    panels = [("spo2", np.arange(99, 83, -1), "你現在覺得怎麼樣？", "SENSE", ["SENSE_SOB", "SENSE_AIRHUNGER", "SENSE_ITCH"], 90, "q_feel"),
              ("temp", np.round(np.arange(36.0, 40.01, 0.25), 2), "你現在覺得怎麼樣？", "SENSE", ["SENSE_HOT", "SENSE_THIRSTY", "SENSE_ITCH"], 38.3, "q_feel"),
              ("min_since_turn", np.arange(0, 301, 20), "需要什麼幫忙嗎？", "NEED", ["NEED_TURN", "NEED_SUCTION"], 120, "q_need"),
              ("cpot", np.arange(0, 9), "需要什麼幫忙嗎？", "NEED", ["NEED_ANALGESIC", "NEED_SUCTION"], 3, "q_need")]
    res = {}
    for key, xs, q, cat, aids, thr, qk in panels:
        R = {a: [] for a in aids}
        for x in xs:
            per = {a: [] for a in aids}
            for b in bases:
                s = dict(b); s[key] = float(x) if key == "temp" else int(x)
                sc = m.score_state(q, s)
                for a in aids: per[a].append(within_rank(sc, a, cat))
            for a in aids: R[a].append(float(np.mean(per[a])))
        res[key] = {"x": [float(v) for v in xs], "ranks": R, "thr": thr, "q": qk, "n_cat": len(IN_CAT[cat])}
    return res


def rules_vs_model(m, n=1500):
    eng = RuleEngine(); rows = load_rows("test", "caregiver", limit=n, seed=1)
    pairs = {}
    for r in rows:
        scope = SCOPE.get(r["intent"], [])
        fired = {x["id"] for x in eng.fire(r["state"])}
        sc = None
        for rule in eng.rules:
            for a, w in rule.get("boost", {}).items():
                if CAT[a] not in scope: continue
                if sc is None: sc = m.scores(r["question"] if not r.get("prev_answer") else f"{r['question']}［上一輪：{LABEL_OF[r['prev_answer']]}］", state_to_vector(r["state"], SPEC))
                rk = within_rank(sc, a, CAT[a])
                d = pairs.setdefault((rule["id"], a), {"w": w, "on": [], "off": []})
                d["on" if rule["id"] in fired else "off"].append(rk)
    out = []
    for (rid, a), d in pairs.items():
        if len(d["on"]) >= 15 and len(d["off"]) >= 15:
            n = len(IN_CAT[CAT[a]]) - 1  # 依類別選項數標準化成百分位（NEED 34 個、SENSE 23 個…）
            out.append({"rule": rid, "answer": a, "w": d["w"], "lift": float((np.mean(d["off"]) - np.mean(d["on"])) / n * 100),
                        "n_on": len(d["on"])})
    return out


GROUPS = [["department="], ["age", "sex=", "airway=", "days_intubated", "days_in_icu", "post_op_day", "surgery_site=", "diet_order="],
          ["hr", "d_hr", "spo2", "d_spo2", "rr", "sbp", "map", "temp", "d_temp", "st_change"],
          ["fio2", "peep", "ppeak", "d_ppeak", "vt", "vent_mode=", "vent_alarm="],
          ["min_since", "cpot", "rass", "hours_since_void", "days_since_bm", "secretion=", "has_foley", "restrained",
           "family_visited", "abd_distension", "vomiting", "scratching"],
          ["hour_"]]


def group_mask(g):
    m = np.zeros(len(FEATURE_NAMES), bool)
    for i, nme in enumerate(FEATURE_NAMES):
        base = nme.split("__")[0]
        m[i] = any(base == p or (p.endswith("=") and nme.startswith(p)) or (p.endswith("_") and nme.startswith(p))
                   or (p in ("min_since", "family_visited") and nme.startswith(p)) for p in g)
    return m


def occlusion(m, n=700):
    rows = load_rows("test", "caregiver", limit=n, seed=2)
    masks = [group_mask(g) for g in GROUPS]
    acc = {}
    for r in rows:
        text = r["question"] if not r.get("prev_answer") else f"{r['question']}［上一輪：{LABEL_OF[r['prev_answer']]}］"
        f = state_to_vector(r["state"], SPEC); base = m.scores(text, f)
        tops = [a for a, g in r["labels"].items() if g >= 3]
        if not tops: continue
        drops = []
        for mk in masks:
            f2 = f.copy(); f2[mk] = 0.0
            drops.append(base - m.scores(text, f2))
        for a in tops:
            acc.setdefault(a, []).append([float(d[AID2IDX[a]]) for d in drops])
    return {a: np.mean(v, 0).tolist() for a, v in acc.items() if len(v) >= 12}


def followup(m):
    b = base_states(1)[0]
    out = {}
    for body in ["BODY_CHEST", "BODY_THROAT", "BODY_ABD", "BODY_LEG_L"]:
        sc = m.score_state(f"那裡怎麼了？［上一輪：{LABEL_OF[body]}］", b)
        idx = np.array(IN_CAT["SENSE"]); p = np.exp(sc[idx] - sc[idx].max()); p /= p.sum()
        order = np.argsort(-p)[:6]
        out[body] = [(ANSWER_IDS[idx[i]], float(p[i])) for i in order]
    return out


# ───────────── 繪圖 ─────────────
COL = ["#1f77b4", "#d62728", "#7f7f7f", "#2ca02c"]


def plot_all(res, lang):
    t = T[lang]; lab = t["lab"]
    # 1 sweeps
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, key, xl in zip(axs.flat, ["spo2", "temp", "min_since_turn", "cpot"], ["spo2", "temp", "turn", "cpot"]):
        d = res["sweeps"][key]
        for c, (a, ys) in zip(COL, d["ranks"].items()):
            ax.plot(d["x"], ys, "-o", ms=3.5, color=c, label=lab(a), lw=2)
        ax.axvline(d["thr"], ls="--", color="#999"); ax.text(d["thr"], 1.0, f" {t['thr']}", color="#777", fontsize=9, va="bottom")
        ax.invert_yaxis(); ax.set_ylim(min(12, d["n_cat"]) + .5, .5)
        if key == "spo2": ax.invert_xaxis()
        ax.set_xlabel(t[xl]); ax.set_ylabel(t["rank"]); ax.set_title(t[d["q"]] + t["avg"], fontsize=11)
        ax.legend(fontsize=9, frameon=False); ax.grid(alpha=.25)
    fig.suptitle(t["s1"], fontsize=14, weight="bold"); fig.tight_layout(); fig.savefig(OUT / f"1_sweeps_{lang}.png", dpi=130); plt.close(fig)

    # 2 rules vs model
    pr = sorted(res["rules"], key=lambda x: -x["lift"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1.5]})
    ws = sorted({p["w"] for p in pr}); data = [[p["lift"] for p in pr if p["w"] == w] for w in ws]
    a1.boxplot(data, tick_labels=[f"{t['w']} {w}\n(n={len(d)})" for w, d in zip(ws, data)], widths=.5)
    for i, d in enumerate(data):
        a1.scatter(np.random.default_rng(0).normal(i + 1, .06, len(d)), d, s=14, alpha=.6, color=COL[i % 4])
    a1.axhline(0, color="#999", lw=1); a1.set_ylabel(t["lift"]); a1.grid(alpha=.25, axis="y")
    top = pr[:18][::-1]
    a2.barh([f"{p['rule'].split('_',1)[1]} → {lab(p['answer'])}" for p in top], [p["lift"] for p in top],
            color=[{1: "#9ecae1", 2: "#4292c6", 3: "#08519c"}[p["w"]] for p in top])
    a2.set_xlabel(t["lift"]); a2.grid(alpha=.25, axis="x"); a2.tick_params(axis="y", labelsize=9)
    for w, c in {1: "#9ecae1", 2: "#4292c6", 3: "#08519c"}.items(): a2.bar(0, 0, color=c, label=f"{t['w']} {w}")
    a2.legend(frameon=False, loc="lower right")
    pos = np.mean([p["lift"] > 0 for p in pr]) * 100
    fig.suptitle(t["s2"] + f"\n{len(pr)} pairs · {pos:.0f}% > 0 · Spearman ρ(weight, lift) = {res['rho']:.2f}", fontsize=13, weight="bold"); fig.tight_layout()
    fig.savefig(OUT / f"2_rules_{lang}.png", dpi=130); plt.close(fig)

    # 3 occlusion heatmap
    occ = res["occlusion"]; keys = sorted([a for a in occ if max(occ[a]) >= 0.2], key=lambda a: -max(occ[a]))[:14]
    M = np.array([occ[a] for a in keys])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(keys) + 2.2))
    v = np.abs(M).max(); im = ax.imshow(M, cmap="RdBu_r", aspect="auto", vmin=-v, vmax=v)
    ax.set_xticks(range(len(t["groups"])), t["groups"], rotation=20, ha="right")
    ax.set_yticks(range(len(keys)), [lab(a) for a in keys])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > v * .6 else "black")
    fig.colorbar(im, ax=ax, shrink=.7); ax.set_title(t["s3"] + "\n" + t["s3c"], fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / f"3_occlusion_{lang}.png", dpi=130); plt.close(fig)

    # 4 follow-up
    fu = res["followup"]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharex=True)
    for ax, (body, items) in zip(axs, fu.items()):
        items = items[::-1]
        ax.barh([lab(a) for a, _ in items], [p for _, p in items], color="#2a9d8f")
        ax.set_title(t["prev"] + (LABEL_OF[body] if lang == "zh" else BODY_EN[body]), fontsize=12)
        ax.grid(alpha=.25, axis="x")
    axs[0].set_xlabel(t["prob"]); fig.suptitle(t["s4"], fontsize=13, weight="bold"); fig.tight_layout()
    fig.savefig(OUT / f"4_followup_{lang}.png", dpi=130); plt.close(fig)


def main():
    m = Model()
    res = {"sweeps": sweeps(m)}; print("sweeps ok")
    res["rules"] = rules_vs_model(m); print("rules ok", len(res["rules"]))
    from scipy.stats import spearmanr
    res["rho"] = float(spearmanr([p["w"] for p in res["rules"]], [p["lift"] for p in res["rules"]]).correlation)
    res["occlusion"] = occlusion(m); print("occlusion ok")
    res["followup"] = followup(m)
    (ROOT / "results" / "explain.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for lang in ("zh", "en"): plot_all(res, lang)


if __name__ == "__main__":
    main()
