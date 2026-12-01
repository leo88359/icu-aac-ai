// 驗證 docs/js/engine.js 與 Python 訓練端的規則引擎、特徵向量完全一致
import { readFileSync } from "node:fs";
import { evaluate, stateToVector, WordPieceTokenizer } from "../docs/js/engine.js";
const rd = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf-8"));
const rules = rd("../docs/data/rules.json"), { answers } = rd("../docs/data/answers.json");
const spec = rd("../docs/model/feature_spec.json"), fx = rd("./parity_fixture.json");
let bad = 0, maxd = 0;
const eq = (a, b) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());
for (const f of fx) {
  const ev = evaluate(f.state, rules, answers);
  if (JSON.stringify(ev.fired) !== JSON.stringify(f.fired) || !eq(ev.boost, f.boost) || !eq(ev.suppressed, f.suppressed)) {
    if (bad++ < 3) console.log("MISMATCH", ev.fired, f.fired);
  }
  const v = stateToVector(f.state, spec);
  f.vec.forEach((x, i) => { maxd = Math.max(maxd, Math.abs(x - v[i])); });
}
console.log(`規則引擎：${fx.length - bad}/${fx.length} 一致；特徵向量最大誤差 ${maxd.toExponential(2)}`);
// 斷詞器：檢查問句庫的字是否都在詞表內
const tok = new WordPieceTokenizer(readFileSync(new URL("../docs/model/vocab.txt", import.meta.url), "utf-8"));
for (const t of ["阿伯，你明天早餐想吃什麼呢［上一輪：肚子］", "【病人主動】身體不舒服", "要不要抽痰?CPOT 3"]) {
  const e = tok.encode(t); console.log(t, "→", e.ids.length, "tokens, UNK", e.unk, e.ids.slice(0, 12).join(","));
}
if (bad || maxd > 1e-3) process.exit(1);
