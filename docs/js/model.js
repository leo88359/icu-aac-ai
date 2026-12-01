// AI 模型：ONNX Runtime Web 在瀏覽器內離線推論（WebAssembly，不需伺服器、病人資料不離開裝置）
// 每次只推論一筆（batch=1、不補長度），對應 Colab 匯出時驗證過的設定。

const ORT_VERSION = "1.20.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error(`無法載入 ${src}`));
    document.head.appendChild(s);
  });
}

export class Ranker {
  constructor() { this.session = null; this.nFeat = 0; }

  async load(modelUrl, nFeat, onProgress) {
    this.nFeat = nFeat;
    if (!globalThis.ort) await loadScript(`${ORT_BASE}ort.min.js`);
    const ort = globalThis.ort;
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.wasm.numThreads = 1; // GitHub Pages 沒有跨來源隔離標頭，使用單執行緒
    onProgress?.("下載模型中…");
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`模型下載失敗（${resp.status}）`);
    const total = Number(resp.headers.get("content-length")) || 0;
    const reader = resp.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      if (total) onProgress?.(`下載模型中… ${Math.round((got / total) * 100)}%`);
    }
    const buf = new Uint8Array(got); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    onProgress?.("初始化模型…");
    this.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    return this;
  }

  get ready() { return Boolean(this.session); }

  async score(ids, features) {
    const ort = globalThis.ort;
    const n = ids.length;
    const feeds = {
      input_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, n]),
      attention_mask: new ort.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]),
      features: new ort.Tensor("float32", features, [1, this.nFeat]),
    };
    const t0 = performance.now();
    const out = await this.session.run(feeds);
    return { scores: out.scores.data, ms: performance.now() - t0 };
  }
}
