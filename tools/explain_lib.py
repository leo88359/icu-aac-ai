"""可解釋性分析共用：載入 App 實際使用的 int8 ONNX 模型，Python 端重現 App 的推論。"""
from __future__ import annotations
import json, sys, unicodedata
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train")); sys.path.insert(0, str(ROOT / "sim"))
from features import state_to_vector, row_text, ANSWER_IDS, AID2IDX, LABEL_OF  # noqa: E402

MODEL = ROOT / "docs" / "model"
SPEC = json.loads((MODEL / "feature_spec.json").read_text(encoding="utf-8"))


def _cjk(cp):
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or
            0x2A700 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def _punct(ch):
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126: return True
    return unicodedata.category(ch).startswith("P")


class WordPiece:
    """與 docs/js/engine.js 的 WordPieceTokenizer 相同邏輯（BERT 中文：逐字切分、小寫）"""
    def __init__(self, max_len=48):
        lines = (MODEL / "vocab.txt").read_text(encoding="utf-8").split("\n")
        self.v = {t: i for i, t in enumerate(lines) if t != "" or i == 0}
        self.max_len = max_len

    def basic(self, text):
        out = ""
        for ch in text:
            cp = ord(ch)
            if cp in (0, 0xFFFD) or unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\t\n\r": continue
            if ch.isspace(): out += " "
            elif _cjk(cp): out += f" {ch} "
            else: out += ch
        toks = []
        for w in out.split():
            w = "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")
            cur = ""
            for ch in w:
                if _punct(ch):
                    if cur: toks.append(cur)
                    toks.append(ch); cur = ""
                else: cur += ch
            if cur: toks.append(cur)
        return toks

    def wordpiece(self, w):
        if len(w) > 100: return [self.v["[UNK]"]]
        ids, s = [], 0
        while s < len(w):
            e, f = len(w), None
            while s < e:
                sub = w[s:e] if s == 0 else "##" + w[s:e]
                if sub in self.v: f = self.v[sub]; break
                e -= 1
            if f is None: return [self.v["[UNK]"]]
            ids.append(f); s = e
        return ids

    def encode(self, text):
        ids = [self.v["[CLS]"]]
        for w in self.basic(text): ids += self.wordpiece(w)
        ids = ids[: self.max_len - 1] + [self.v["[SEP]"]]
        return ids


class Model:
    def __init__(self):
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(str(MODEL / "model_int8.onnx"), so)
        self.tok = WordPiece(SPEC.get("max_len", 48))
        self._cache = {}

    def scores(self, text: str, feat: np.ndarray) -> np.ndarray:
        ids = self._cache.setdefault(text, self.tok.encode(text))
        out = self.s.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                                "features": feat.reshape(1, -1).astype(np.float32)})[0][0]
        return out

    def score_state(self, text, state):
        return self.scores(text, state_to_vector(state, SPEC))


def rank_of(scores, aid, allowed=None):
    """答案在全部（或允許的）答案中的名次，1 = 第一名"""
    idx = np.arange(len(scores)) if allowed is None else np.array(allowed)
    order = idx[np.argsort(-scores[idx])]
    return int(np.where(order == AID2IDX[aid])[0][0]) + 1


def load_rows(split="test", mode=None, limit=None, seed=0):
    rows = []
    with open(ROOT / "data" / "generated" / "dataset.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == split and (mode is None or r["mode"] == mode): rows.append(r)
    if limit and len(rows) > limit:
        rng = np.random.default_rng(seed); rows = [rows[i] for i in rng.choice(len(rows), limit, replace=False)]
    return rows
