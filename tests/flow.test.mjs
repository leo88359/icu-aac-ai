// 流程測試（不含 ONNX 模型）：病例 → 事件 → 規則層排序與危急置頂
import { readFileSync } from "node:fs";
import { evaluate, rankAnswers, fallbackScores, stateToVector } from "../docs/js/engine.js";
import { initialState, applyEvent } from "../docs/js/simulator.js";
const rd = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf-8"));
const rules = rd("../docs/data/rules.json"), { answers } = rd("../docs/data/answers.json");
const cases = rd("../docs/data/cases.json"), spec = rd("../docs/model/feature_spec.json");
const c = cases.find((x) => x.template === "pneumonia_rf");
const s = initialState(c, 10);
for (const e of ["desat", "high_pressure", "secretion_buildup"]) applyEvent(s, e);
const ev = evaluate(s, rules, answers);
console.log("病例：", c.narrative);
console.log("SpO2", s.spo2, "d", s.d_spo2, "Ppeak", s.ppeak, "d", s.d_ppeak, "→ 觸發規則", ev.fired.join(","));
const ids = spec.answer_ids;
const items = rankAnswers({ scores: fallbackScores("【病人主動】首頁", ids, answers, ev), answerIds: ids, answers, ev, scope: ["SENSE", "NEED", "PERSON", "BODY"] });
console.log("前 6：", items.slice(0, 6).map((a) => `${a.urgentPinned ? "⚠" : ""}${a.label}`).join("、"));
console.log("理由：", items[0].label, items[0].reasons);
const food = rankAnswers({ scores: fallbackScores("你想吃什麼", ids, answers, ev), answerIds: ids, answers, ev });
console.log("問吃什麼（", s.diet_order, "）前 4：", food.slice(0, 4).map((a) => `${a.urgentPinned ? "⚠" : ""}${a.label}${a.suppressedNote ? "[" + a.suppressedNote + "]" : ""}`).join("、"));
console.log("特徵維度", stateToVector(s, spec).length, "=", spec.feature_names.length);
if (!items[0].urgentPinned) process.exit(1);
// 流質飲食：可吃的流質排前面，其他食物在後面並標示
const s2 = initialState(cases.find((x) => x.diet_order === "full_liquid"), 12);
const ev2 = evaluate(s2, rules, answers);
const f2 = rankAnswers({ scores: fallbackScores("你想吃什麼", ids, answers, ev2), answerIds: ids, answers, ev: ev2 });
console.log("流質飲食 問吃什麼 前 8：", f2.slice(0, 8).map((a) => `${a.label}${a.suppressedNote ? "[" + a.suppressedNote + "]" : ""}`).join("、"));
