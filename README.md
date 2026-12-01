# icu-aac-ai

以 AI 提升人工氣道（插管／氣切）病人溝通效率的智慧溝通板 — 碩士論文（2022）重現與升級版。

> 完整的三語（繁中／English／日本語）說明將在第 5 步完成。

## 目前進度
- [x] 第 1 步：答案庫（129 個，階層式）＋臨床規則表（39 條，RT 審核）— `data/`
- [x] 第 2 步：病例模擬器（21 類內外科範本 → 200 個病例）＋訓練資料產生 — `sim/`
- [x] 第 3 步：訓練與消融評估程式＋Colab notebook — `train/`、`notebooks/`（CPU 基準結果見 `results/RESULTS.md`；Transformer 待 Colab 執行）
- [x] 第 4 步：PWA App — `docs/`（GitHub Pages）；JS 與 Python 一致性測試 `node tests/parity.test.mjs`
- [ ] 第 5 步：三語 README

## 產生資料
```bash
pip install -r requirements.txt
python sim/build_dataset.py   # 約 3 秒，輸出到 data/generated/
```

## 訓練模型（Google Colab）
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leo88359/icu-aac-ai/blob/main/notebooks/train_colab.ipynb)

CPU 快速驗證（不需 GPU）：`python train/baseline_cpu.py && python train/report.py`
