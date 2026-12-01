"""彙整 results/*.json → results/RESULTS.md（表格）與 results/ablation.png（長條圖）。

執行：python train/report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ORDER = ["bge_text", "bge_dept", "bge_full", "bert_dept"]
METRICS = ["MAP", "MRR", "Top3", "nDCG@5", "UrgentRecall@3"]


def load():
    rows = []
    cpu = RES / "baseline_cpu.json"
    if cpu.exists():
        names = {"text_only": "純文字", "text_dept": "文字＋科別（論文設計）", "text_full": "文字＋完整臨床資料"}
        for fs, r in json.loads(cpu.read_text(encoding="utf-8")).items():
            en = {"text_only": "Text only", "text_dept": "Text + department", "text_full": "Text + full clinical"}
            rows.append({"name": f"CPU 基準｜{names[fs]}", "model": "TF-IDF＋MLP", "test": r,
                         "en": f"CPU TF-IDF: {en[fs]}"})
    for n in ORDER:
        p = RES / f"{n}.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            en = {"bge_text": "bge-small: Text only", "bge_dept": "bge-small: Text + department (thesis design)",
                  "bge_full": "bge-small: Text + full clinical (this project)",
                  "bert_dept": "bert-base-chinese: Text + department (thesis model)"}[n]
            rows.append({"name": r["desc"], "en": en, "model": r["encoder"].split("/")[-1], "test": r["test"],
                         "params": r.get("params_M"), "minutes": r.get("train_min")})
    return rows


def main():
    rows = load()
    L = ["# 消融實驗結果（測試集）", "",
         "測試集＝訓練時沒看過的 30 個病例＋沒看過的問句說法。相關答案＝標註分級 ≥ 2。", "",
         "| 設定 | 模型 | " + " | ".join(METRICS) + " | 病人主動 MAP | 是非題 MAP |",
         "|---|---|" + "---|" * (len(METRICS) + 2)]
    for r in rows:
        t = r["test"]
        L.append(f"| {r['name']} | {r['model']} | " + " | ".join(str(t["all"][m]) for m in METRICS)
                 + f" | {t['patient']['MAP']} | {t['yes_no']['MAP']} |")
    (RES / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 圖例用英文，避免沒有中文字型的環境（如 Colab）顯示成方框
        colors = ["#c9d6da", "#9fb4bb", "#6f8f99", "#f2c38b", "#e59a4f", "#0f6b80", "#b46a9a"]
        fig, ax = plt.subplots(figsize=(11, 4.8))
        w = 0.8 / len(rows)
        for i, r in enumerate(rows):
            ax.bar([j + i * w for j in range(len(METRICS))], [r["test"]["all"][m] or 0 for m in METRICS],
                   width=w, label=r["en"], color=colors[i % len(colors)],
                   edgecolor="#123" if "this project" in r["en"] else "none", linewidth=1.2)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(METRICS))]); ax.set_xticklabels(METRICS)
        ax.set_ylim(0, 1); ax.set_ylabel("score (test set)")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        ax.set_title("Ablation: adding clinical data improves answer ranking", loc="left")
        fig.tight_layout(); fig.savefig(RES / "ablation.png", dpi=150)
        print("已輸出 results/ablation.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
