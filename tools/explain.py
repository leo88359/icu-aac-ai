"""可解釋性分析：用 App 實際載入的 int8 ONNX 模型，回答「AI 為什麼這樣排序」。

產出 assets/explain/*.png（zh／en／ja 三版；問句與答案保留繁中語料，en／ja 版附翻譯）與 results/explain.json：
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
# 圖中的關鍵字（問句、答案）一律保留原本的繁體中文語料，英文版／日文版在旁邊附上翻譯
TR = {  # id: (English, 日本語)
    "SENSE_SOB": ("short of breath", "息苦しい"), "SENSE_AIRHUNGER": ("can't get air", "息が吸えない"),
    "SENSE_ITCH": ("itchy", "かゆい"), "SENSE_HOT": ("hot", "暑い"), "SENSE_COLD": ("cold", "寒い"),
    "SENSE_THIRSTY": ("thirsty", "喉が渇く"), "SENSE_PAIN": ("pain", "痛い"), "SENSE_TIGHT": ("tight", "圧迫感"),
    "SENSE_CHESTPAIN": ("chest pain", "胸痛"), "SENSE_PALP": ("palpitations", "動悸"), "SENSE_SPUTUM": ("sputum", "痰"),
    "SENSE_DRYMOUTH": ("dry mouth", "口の渇き"), "SENSE_TUBE": ("tube discomfort", "チューブが不快"),
    "SENSE_BLOAT": ("bloated", "張る"), "SENSE_NAUSEA": ("nauseous", "吐き気"), "SENSE_HUNGRY": ("hungry", "空腹"),
    "SENSE_NUMB": ("numb", "しびれ"), "SENSE_SORE": ("sore", "だるい痛み"), "SENSE_DIZZY": ("dizzy", "めまい"),
    "NEED_TURN": ("turn me", "体位変換"), "NEED_SUCTION": ("suction", "吸引"), "NEED_ANALGESIC": ("pain medicine", "鎮痛薬"),
    "NEED_FAN": ("fan", "扇風機"), "NEED_BEDUP": ("raise bed", "ベッドを起こす"), "NEED_NOBLANKET": ("remove blanket", "布団を外す"),
    "NEED_ORALCARE": ("oral care", "口腔ケア"), "NEED_WRITE": ("write", "字を書きたい"), "SOCIAL_LONELY": ("want company", "誰かにいてほしい"),
    "BODY_ABD": ("abdomen", "おなか"), "BODY_BACK": ("back", "背中"), "BODY_BREATH": ("breathing", "呼吸"),
    "BODY_CHEST": ("chest", "胸"), "BODY_LEG_L": ("left leg", "左足"), "BODY_THROAT": ("throat", "のど"),
}
RULE_NAME = {  # 規則是臨床條件（不是語料），用各語言的名稱
    "R01_desat": ("血氧下降", "Desaturation", "SpO₂低下"), "R02_tachypnea": ("呼吸急促", "Tachypnea", "頻呼吸"),
    "R07_ett_discomfort": ("經口插管不適", "ETT discomfort", "経口挿管の不快"), "R09_trach": ("氣切", "Tracheostomy", "気管切開"),
    "R12_fever": ("發燒", "Fever", "発熱"), "R14_chest_cardiac": ("心臟科＋生命徵象變化", "Cardiac + vitals change", "心臓科＋バイタル変化"),
    "R20_pain_high": ("CPOT 偏高", "High CPOT", "CPOT 高値"), "R22_abd_surgery": ("腹部術後", "Abdominal surgery", "腹部術後"),
    "R23_chest_cardiac_surgery": ("胸部／心臟術後", "Chest/cardiac surgery", "胸部・心臓術後"),
    "R26_abd_distension": ("腹脹", "Abd. distension", "腹部膨満"), "R30_turn_due": ("該翻身了", "Turn due", "体位変換の時間"),
    "R52_long_stay": ("住加護病房多天", "Long ICU stay", "ICU 長期滞在"),
}
Q_FEEL, Q_NEED, Q_FU = "你現在覺得怎麼樣？", "需要什麼幫忙嗎？", "那裡怎麼了？"
QTR = {Q_FEEL: ("How do you feel now?", "今の気分はどう？"), Q_NEED: ("What do you need?", "何か手伝おうか？"),
       Q_FU: ("What's wrong there?", "そこはどうしたの？")}
LI = {"zh": None, "en": 0, "ja": 1}


def lab(a, lang):
    zh = LABEL_OF[a]
    if lang == "zh" or a not in TR: return zh
    t = TR[a][LI[lang]]
    return f"{zh} ({t})" if lang == "en" else f"{zh}（{t}）"


def qlab(q, lang):
    if lang == "zh": return f"「{q}」"
    t = QTR[q][LI[lang]]
    return f"「{q}」 (\"{t}\")" if lang == "en" else f"「{q}」（{t}）"


def rule_lab(r, lang):
    return RULE_NAME.get(r, (r, r, r))[{"zh": 0, "en": 1, "ja": 2}[lang]]


T = {
    "zh": {"rank": "在同類選項中的名次（1 = 第一個）", "avg": "（40 位病人平均）", "thr": "規則門檻", "q": "問：",
           "s1": "反事實掃描：只改變一個臨床數值，其餘不變", "spo2": "SpO₂ (%)", "temp": "體溫 (°C)",
           "turn": "距上次翻身（分鐘）", "cpot": "CPOT 疼痛分數",
           "s2": "規則表的權重 vs 模型自己學到的效果（測試集）", "w": "規則權重",
           "lift": "規則成立時，該答案在同類選項中往前移（百分位）",
           "s2b": "{n} 組規則→答案・{p:.0f}% 往前移・Spearman ρ（權重, 效果）= {r:.2f}",
           "s3": "遮蔽分析：拿掉一類資料後，答案分數下降多少",
           "s3c": "（數字 = 分數下降量；紅＝靠這類資料提高此答案，藍＝這類資料反而壓低此答案）",
           "groups": ["科別・診斷", "基本資料", "生命徵象", "呼吸器", "護理事件・量表", "時間"],
           "s4": "多輪追問：同一句{q}，上一輪部位不同，選項就不同", "prev": "上一輪：",
           "prob": "模型信心（範圍內 softmax）"},
    "en": {"rank": "Rank within its category (1 = first)", "avg": " — mean of 40 patients", "thr": "rule threshold", "q": "Q: ",
           "s1": "Counterfactual sweep: change one clinical value, keep everything else", "spo2": "SpO₂ (%)",
           "temp": "Temperature (°C)", "turn": "Minutes since last turn", "cpot": "CPOT pain score",
           "s2": "Rule weight in the rule table vs. effect the model learned (test set)", "w": "rule weight",
           "lift": "Moved up within its category when the rule fires (percentile pts)",
           "s2b": "{n} rule→answer pairs · {p:.0f}% move up · Spearman ρ(weight, effect) = {r:.2f}",
           "s3": "Occlusion: score drop when one data group is removed",
           "s3c": "(value = score drop; red = this group pushes the answer up, blue = pushes it down)",
           "groups": ["Department/Dx", "Demographics", "Vital signs", "Ventilator", "Nursing events/scales", "Time"],
           "s4": "Multi-turn: the same follow-up {q} gives different options depending on the previous answer",
           "prev": "Previous: ", "prob": "Model confidence (softmax within category)"},
    "ja": {"rank": "同じカテゴリー内の順位（1 = 最上位）", "avg": "（患者 40 人の平均）", "thr": "ルールのしきい値", "q": "質問：",
           "s1": "反実仮想スイープ：臨床の値を 1 つだけ変え、ほかは固定", "spo2": "SpO₂ (%)", "temp": "体温 (°C)",
           "turn": "前回の体位変換からの時間（分）", "cpot": "CPOT 疼痛スコア",
           "s2": "ルール表の重み vs モデルが学んだ効果（テストセット）", "w": "ルールの重み",
           "lift": "ルール成立時にカテゴリー内で上がった幅（パーセンタイル）",
           "s2b": "ルール→回答 {n} 組・{p:.0f}% が上昇・Spearman ρ（重み, 効果）= {r:.2f}",
           "s3": "遮蔽分析：データのグループを 1 つ隠したときのスコア低下",
           "s3c": "（数値 = スコアの低下量。赤＝そのデータで回答が上がる、青＝そのデータで回答が下がる）",
           "groups": ["診療科・診断", "基本情報", "バイタル", "人工呼吸器", "看護イベント・スケール", "時間"],
           "s4": "追加質問：同じ{q}でも、前回の部位によって選択肢が変わる", "prev": "前回：",
           "prob": "モデルの確信度（カテゴリー内 softmax）"},
}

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
    panels = [("spo2", np.arange(99, 83, -1), Q_FEEL, "SENSE", ["SENSE_SOB", "SENSE_AIRHUNGER", "SENSE_ITCH"], 90),
              ("temp", np.round(np.arange(36.0, 40.01, 0.25), 2), Q_FEEL, "SENSE", ["SENSE_HOT", "SENSE_THIRSTY", "SENSE_ITCH"], 38.3),
              ("min_since_turn", np.arange(0, 301, 20), Q_NEED, "NEED", ["NEED_TURN", "NEED_SUCTION"], 120),
              ("cpot", np.arange(0, 9), Q_NEED, "NEED", ["NEED_ANALGESIC", "NEED_SUCTION"], 3)]
    res = {}
    for key, xs, q, cat, aids, thr in panels:
        R = {a: [] for a in aids}
        for x in xs:
            per = {a: [] for a in aids}
            for b in bases:
                s = dict(b); s[key] = float(x) if key == "temp" else int(x)
                sc = m.score_state(q, s)
                for a in aids: per[a].append(within_rank(sc, a, cat))
            for a in aids: R[a].append(float(np.mean(per[a])))
        res[key] = {"x": [float(v) for v in xs], "ranks": R, "thr": thr, "q": q, "n_cat": len(IN_CAT[cat])}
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
        sc = m.score_state(f"{Q_FU}［上一輪：{LABEL_OF[body]}］", b)
        idx = np.array(IN_CAT["SENSE"]); p = np.exp(sc[idx] - sc[idx].max()); p /= p.sum()
        order = np.argsort(-p)[:6]
        out[body] = [(ANSWER_IDS[idx[i]], float(p[i])) for i in order]
    return out


# ───────────── 繪圖 ─────────────
COL = ["#1f77b4", "#d62728", "#7f7f7f", "#2ca02c"]


def plot_all(res, lang):
    # 日文版用日文字形（Noto Sans CJK JP 也涵蓋繁中字），其餘用繁中字形
    plt.rcParams["font.family"] = ["Noto Sans CJK JP" if lang == "ja" else "Noto Sans CJK TC", "DejaVu Sans"]
    t = T[lang]; L = lambda a: lab(a, lang)
    # 1 sweeps
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for ax, key, xl in zip(axs.flat, ["spo2", "temp", "min_since_turn", "cpot"], ["spo2", "temp", "turn", "cpot"]):
        d = res["sweeps"][key]
        for c, (a, ys) in zip(COL, d["ranks"].items()):
            ax.plot(d["x"], ys, "-o", ms=3.5, color=c, label=L(a), lw=2)
        ax.axvline(d["thr"], ls="--", color="#999"); ax.text(d["thr"], 1.0, f" {t['thr']}", color="#777", fontsize=9, va="bottom")
        ax.set_ylim(min(12, d["n_cat"]) + .5, .5)
        if key == "spo2": ax.invert_xaxis()
        ax.set_xlabel(t[xl]); ax.set_ylabel(t["rank"]); ax.set_title(t["q"] + qlab(d["q"], lang) + t["avg"], fontsize=10.5)
        ax.legend(fontsize=9, frameon=False); ax.grid(alpha=.25)
    fig.suptitle(t["s1"], fontsize=14, weight="bold"); fig.tight_layout(); fig.savefig(OUT / f"1_sweeps_{lang}.png", dpi=130); plt.close(fig)

    # 2 rules vs model
    pr = sorted(res["rules"], key=lambda x: -x["lift"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 1.6]})
    ws = sorted({p["w"] for p in pr}); data = [[p["lift"] for p in pr if p["w"] == w] for w in ws]
    a1.boxplot(data, tick_labels=[f"{t['w']} {w}\n(n={len(d)})" for w, d in zip(ws, data)], widths=.5)
    for i, d in enumerate(data):
        a1.scatter(np.random.default_rng(0).normal(i + 1, .06, len(d)), d, s=14, alpha=.6, color=COL[i % 4])
    a1.axhline(0, color="#999", lw=1); a1.set_ylabel(t["lift"]); a1.grid(alpha=.25, axis="y")
    top = pr[:18][::-1]; cw = {1: "#9ecae1", 2: "#4292c6", 3: "#08519c"}
    a2.barh([f"{rule_lab(p['rule'], lang)} → {L(p['answer'])}" for p in top], [p["lift"] for p in top],
            color=[cw[p["w"]] for p in top])
    a2.set_xlabel(t["lift"]); a2.grid(alpha=.25, axis="x"); a2.tick_params(axis="y", labelsize=9)
    for w, c in cw.items(): a2.bar(0, 0, color=c, label=f"{t['w']} {w}")
    a2.legend(frameon=False, loc="lower right")
    pos = np.mean([p["lift"] > 0 for p in pr]) * 100
    fig.suptitle(t["s2"] + "\n" + t["s2b"].format(n=len(pr), p=pos, r=res["rho"]), fontsize=13, weight="bold"); fig.tight_layout()
    fig.savefig(OUT / f"2_rules_{lang}.png", dpi=130); plt.close(fig)

    # 3 occlusion heatmap
    occ = res["occlusion"]; keys = sorted([a for a in occ if max(occ[a]) >= 0.2], key=lambda a: -max(occ[a]))[:14]
    M = np.array([occ[a] for a in keys])
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(keys) + 2.4))
    v = np.abs(M).max(); im = ax.imshow(M, cmap="RdBu_r", aspect="auto", vmin=-v, vmax=v)
    ax.set_xticks(range(len(t["groups"])), t["groups"], rotation=20, ha="right")
    ax.set_yticks(range(len(keys)), [L(a) for a in keys])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > v * .6 else "black")
    fig.colorbar(im, ax=ax, shrink=.7); ax.set_title(t["s3"] + "\n" + t["s3c"], fontsize=11.5)
    fig.tight_layout(); fig.savefig(OUT / f"3_occlusion_{lang}.png", dpi=130); plt.close(fig)

    # 4 follow-up
    fu = res["followup"]
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True)
    for ax, (body, items) in zip(axs.flat, fu.items()):
        items = items[::-1]
        ax.barh([L(a) for a, _ in items], [p for _, p in items], color="#2a9d8f")
        ax.set_title(t["prev"] + L(body), fontsize=12)
        ax.grid(alpha=.25, axis="x")
    for ax in axs[1]: ax.set_xlabel(t["prob"])
    fig.suptitle(t["s4"].format(q=qlab(Q_FU, lang)), fontsize=13, weight="bold"); fig.tight_layout()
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
    for lang in ("zh", "en", "ja"): plot_all(res, lang)


if __name__ == "__main__":
    main()
