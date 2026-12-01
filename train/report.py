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
            rows.append({"name": f"CPU 基準｜{names[fs]}", "model": "TF-IDF＋MLP", "test": r})
    for n in ORDER:
        p = RES / f"{n}.json"
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"name": r["desc"], "model": r["encoder"].split("/")[-1], "test": r["test"],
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
        from matplotlib import font_manager
        for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "WenQuanYi Zen Hei"):
            if any(f in x.name for x in font_manager.fontManager.ttflist):
                plt.rcParams["font.family"] = f; break
        fig, ax = plt.subplots(figsize=(10, 4.5))
        w = 0.8 / len(rows)
        for i, r in enumerate(rows):
            ax.bar([j + i * w for j in range(len(METRICS))], [r["test"]["all"][m] or 0 for m in METRICS],
                   width=w, label=r["name"])
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(METRICS))]); ax.set_xticklabels(METRICS)
        ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="lower right"); ax.set_title("Ablation on test set")
        fig.tight_layout(); fig.savefig(RES / "ablation.png", dpi=150)
        print("已輸出 results/ablation.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
