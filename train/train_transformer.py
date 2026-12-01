"""Transformer 多模態排序模型：訓練、消融評估、匯出 ONNX（在 Google Colab GPU 上執行）。

架構：
  問句 ──► 中文 encoder（[CLS] 向量）──┐
                                        ├─► 融合 MLP ──► 129 個答案的分數
  臨床特徵（117 維）──► 特徵 MLP ───────┘

損失函數：ListNet（以分級標註的分布為目標的排序損失）＋ 0.5 × 二元交叉熵

用法：
  python train/train_transformer.py                    # 跑全部實驗（4 組）
  python train/train_transformer.py --runs bge_full    # 只跑一組
  python train/train_transformer.py --export bge_full  # 匯出 App 用的 ONNX 模型
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (ANSWER_IDS, ROOT, availability, build_spec, feature_mask, load_rows,  # noqa: E402
                      row_target, row_text, state_to_vector, suppressed_vector)
from metrics import evaluate  # noqa: E402

RUNS = {
    # 名稱: (encoder, 特徵設定, 說明)
    "bge_text":  ("BAAI/bge-small-zh-v1.5", "text_only", "純文字"),
    "bge_dept":  ("BAAI/bge-small-zh-v1.5", "text_dept", "文字＋科別（論文設計）"),
    "bge_full":  ("BAAI/bge-small-zh-v1.5", "text_full", "文字＋完整臨床資料（本專案）"),
    "bert_dept": ("bert-base-chinese",      "text_dept", "論文原模型（Google 中文 BERT）＋科別"),
}
MAX_LEN = 48
OUT = ROOT / "results"
MODELS = ROOT / "models"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ───────────────────────── 資料 ─────────────────────────
class AACDataset(Dataset):
    def __init__(self, rows, spec, fmask):
        self.text = [row_text(r) for r in rows]
        self.feat = np.stack([state_to_vector(r["state"], spec) * fmask for r in rows])
        self.y = np.stack([row_target(r) for r in rows])
        self.avail = np.stack([availability(r["state"]) for r in rows])
        self.supp = np.stack([suppressed_vector(r) for r in rows])

    def __len__(self):
        return len(self.text)

    def __getitem__(self, i):
        return i


def make_collate(ds: AACDataset, tok):
    def collate(idx):
        enc = tok([ds.text[i] for i in idx], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
            "features": torch.tensor(ds.feat[idx]), "y": torch.tensor(ds.y[idx]),
            "avail": torch.tensor(ds.avail[idx]), "idx": torch.tensor(idx),
        }
    return collate


# ───────────────────────── 模型 ─────────────────────────
class AACRanker(nn.Module):
    def __init__(self, encoder_name: str, n_feat: int, n_ans: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        h = self.encoder.config.hidden_size
        self.feat_mlp = nn.Sequential(nn.Linear(n_feat, 128), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(128, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(h + 128, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, n_ans))

    def forward(self, input_ids, attention_mask, features):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(torch.cat([cls, self.feat_mlp(features)], dim=-1))


def loss_fn(logits, y, avail):
    logits = logits.masked_fill(~avail, -1e4)
    gain = (2.0 ** y - 1.0) * avail
    target = gain / gain.sum(-1, keepdim=True).clamp_min(1e-6)
    listnet = -(target * F.log_softmax(logits, -1)).sum(-1).mean()
    bce = F.binary_cross_entropy_with_logits(logits, y / 3.0, weight=avail.float())
    return listnet + 0.5 * bce


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for b in loader:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            lg = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["features"].to(DEVICE))
        out.append(lg.float().cpu().numpy())
    return np.concatenate(out)


def eval_split(P, ds: AACDataset, rows):
    modes = np.array([r["mode"] for r in rows])
    yn = np.array([r["intent"].startswith("yn_") for r in rows])
    res = {"all": evaluate(P, ds.y, ds.avail, ds.supp)}
    for name, sel in (("caregiver", modes == "caregiver"), ("patient", modes == "patient"), ("yes_no", yn)):
        res[name] = evaluate(P[sel], ds.y[sel], ds.avail[sel], ds.supp[sel])
    return res


# ───────────────────────── 訓練 ─────────────────────────
def train_run(name, by, spec, epochs=5, bs=64, seed=0):
    enc_name, fs, desc = RUNS[name]
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(enc_name)
    fmask = feature_mask(fs)
    ds = {s: AACDataset(by[s], spec, fmask) for s in ("train", "val", "test")}
    dl = {s: DataLoader(ds[s], batch_size=bs if s == "train" else 256, shuffle=(s == "train"),
                        collate_fn=make_collate(ds[s], tok)) for s in ds}
    model = AACRanker(enc_name, len(fmask), len(ANSWER_IDS)).to(DEVICE)
    enc_params = list(model.encoder.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 3e-5}, {"params": other, "lr": 1e-3}], weight_decay=0.01)
    steps = epochs * len(dl["train"])
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    best, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tot = 0
        for b in dl["train"]:
            opt.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                lg = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["features"].to(DEVICE))
            loss = loss_fn(lg.float(), b["y"].to(DEVICE), b["avail"].to(DEVICE))
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        val = evaluate(predict(model, dl["val"]), ds["val"].y, ds["val"].avail, ds["val"].supp)
        history.append({"epoch": ep + 1, "loss": round(tot / len(dl["train"]), 4), **{f"val_{k}": v for k, v in val.items()}})
        print(f"[{name}] epoch {ep+1} loss={history[-1]['loss']} val MAP={val['MAP']} MRR={val['MRR']}")
        if val["MAP"] > best:
            best = val["MAP"]; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = eval_split(predict(model, dl["test"]), ds["test"], by["test"])
    result = {"run": name, "encoder": enc_name, "features": fs, "desc": desc,
              "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
              "train_min": round((time.time() - t0) / 60, 1), "history": history, "test": test}
    MODELS.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "run": name}, MODELS / f"{name}.pt")
    tok.save_pretrained(MODELS / f"{name}_tokenizer")
    return result


# ───────────────────────── 匯出 ONNX ─────────────────────────
def export_onnx(name, spec):
    from onnxruntime import InferenceSession
    from onnxruntime.quantization import QuantType, quantize_dynamic
    enc_name, fs, _ = RUNS[name]
    model = AACRanker(enc_name, len(spec["feature_names"]), len(ANSWER_IDS))
    model.load_state_dict(torch.load(MODELS / f"{name}.pt", map_location="cpu")["state_dict"])
    model.eval()
    tok = AutoTokenizer.from_pretrained(MODELS / f"{name}_tokenizer")
    ex = tok(["你哪裡不舒服"], return_tensors="pt")
    feat = torch.zeros(1, len(spec["feature_names"]))
    app = ROOT / "docs" / "model"
    app.mkdir(parents=True, exist_ok=True)
    fp32 = MODELS / f"{name}.onnx"
    kwargs = dict(input_names=["input_ids", "attention_mask", "features"], output_names=["scores"],
                  dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                                "features": {0: "b"}, "scores": {0: "b"}}, opset_version=17)
    try:
        torch.onnx.export(model, (ex["input_ids"], ex["attention_mask"], feat), str(fp32), dynamo=False, **kwargs)
    except TypeError:  # 舊版 torch 沒有 dynamo 參數
        torch.onnx.export(model, (ex["input_ids"], ex["attention_mask"], feat), str(fp32), **kwargs)
    quantize_dynamic(str(fp32), str(app / "model_int8.onnx"), weight_type=QuantType.QInt8)
    # 驗證：量化模型與 PyTorch 的排序是否一致
    sess = InferenceSession(str(app / "model_int8.onnx"))
    with torch.no_grad():
        ref = model(ex["input_ids"], ex["attention_mask"], feat).numpy()
    got = sess.run(None, {"input_ids": ex["input_ids"].numpy(), "attention_mask": ex["attention_mask"].numpy(),
                          "features": feat.numpy()})[0]
    top_ref, top_got = np.argsort(-ref[0])[:5], np.argsort(-got[0])[:5]
    print("PyTorch 前5:", [ANSWER_IDS[i] for i in top_ref])
    print("ONNX int8 前5:", [ANSWER_IDS[i] for i in top_got])
    # App 需要的其他檔案
    # 詞表（依 id 排序寫成 vocab.txt，App 端的 WordPiece 斷詞器使用）
    vocab = tok.get_vocab()
    (app / "vocab.txt").write_text("\n".join(sorted(vocab, key=vocab.get)) + "\n", encoding="utf-8")
    # 驗證：批次＋不同長度（含 padding）時，ONNX 與 PyTorch 仍一致
    texts = ["你哪裡不舒服", "【病人主動】身體不舒服", "阿伯，你明天早餐想吃什麼呢［上一輪：肚子］"]
    b = tok(texts, padding=True, return_tensors="pt")
    fb = torch.randn(len(texts), len(spec["feature_names"])) * 0.5
    with torch.no_grad():
        ref_b = model(b["input_ids"], b["attention_mask"], fb).numpy()
    got_b = sess.run(None, {"input_ids": b["input_ids"].numpy(), "attention_mask": b["attention_mask"].numpy(),
                            "features": fb.numpy()})[0]
    same = [list(np.argsort(-ref_b[i])[:5]) == list(np.argsort(-got_b[i])[:5]) for i in range(len(texts))]
    print("批次＋padding 前5名一致：", same, "｜最大分數誤差", float(np.abs(ref_b - got_b).max()))
    (app / "feature_spec.json").write_text(json.dumps({**spec, "run": name, "feature_set": fs,
                                                       "max_len": MAX_LEN}, ensure_ascii=False), encoding="utf-8")
    size = (app / "model_int8.onnx").stat().st_size / 1e6
    print(f"已匯出 docs/model/model_int8.onnx（{size:.1f} MB）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="bge_text,bge_dept,bge_full,bert_dept")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--export", default=None)
    args = ap.parse_args()
    rows = load_rows()
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    spec = build_spec(by["train"])
    if args.export:
        export_onnx(args.export, spec); return
    OUT.mkdir(exist_ok=True)
    print(f"裝置：{DEVICE}；訓練 {len(by['train'])} 筆、驗證 {len(by['val'])} 筆、測試 {len(by['test'])} 筆")
    for name in args.runs.split(","):
        res = train_run(name, by, spec, epochs=args.epochs)
        (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{name}] 測試集：", json.dumps(res["test"]["all"], ensure_ascii=False))


if __name__ == "__main__":
    main()
