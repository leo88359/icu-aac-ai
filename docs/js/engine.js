// 核心邏輯（與 Python 訓練端完全對應）：規則引擎、特徵向量、斷詞器、App 排序規則層
// 純函式，瀏覽器與 Node 測試共用。

// ───────────── 規則引擎（對應 sim/simulator.py RuleEngine） ─────────────
const C = (x) => {
  if (x === null || x === undefined) throw new Error("null-compare");
  return x;
};

const ruleFnCache = new Map();
function ruleFn(rule) {
  if (!ruleFnCache.has(rule.id)) {
    // 只來自 repo 內的 rules.json（由 tools/build_app_data.py 轉出），非使用者輸入
    // eslint-disable-next-line no-new-func
    ruleFnCache.set(rule.id, new Function("C", "s", `with (s) { return (${rule.when_js}); }`));
  }
  return ruleFnCache.get(rule.id);
}

export function evalRule(rule, state) {
  try {
    return Boolean(ruleFn(rule)(C, state));
  } catch {
    return false;
  }
}

function fmt(template, state) {
  return template.replace(/\{(\w+)\}/g, (_, k) => (state[k] === undefined || state[k] === null ? "?" : state[k]));
}

export function available(answer, state) {
  switch (answer.requires) {
    case "has_surgical_wound": return state.surgery_site !== "none";
    case "airway_trach": return state.airway === "trach";
    case "airway_ett": return state.airway === "ett";
    case "has_foley": return Boolean(state.has_foley);
    case "restrained": return Boolean(state.restrained);
    default: return true;
  }
}

export function evaluate(state, rules, answers) {
  const boost = {}, count = {}, reasons = {}, suppressed = {}, fired = [];
  for (const r of rules) {
    if (!evalRule(r, state)) continue;
    fired.push(r.id);
    const reason = fmt(r.reason, state);
    for (const [aid, w] of Object.entries(r.boost || {})) {
      boost[aid] = Math.max(boost[aid] || 0, w);
      count[aid] = (count[aid] || 0) + 1;
      (reasons[aid] ||= []).push({ rule: r.id, text: reason });
    }
    const sp = r.suppress;
    if (sp) {
      for (const a of answers) {
        let hit = a.category === sp.all_category || (sp.ids || []).includes(a.id);
        if (sp.food_texture_not && a.category === "FOOD" && a.texture) hit = hit || !sp.food_texture_not.includes(a.texture);
        if (hit) suppressed[a.id] = sp.note;
      }
    }
  }
  for (const aid of Object.keys(boost)) if (count[aid] >= 2) boost[aid] = Math.min(3, boost[aid] + 1);
  for (const a of answers) if (!available(a, state)) suppressed[a.id] = "不適用此病人";
  return { boost, reasons, suppressed, fired };
}

// ───────────── 特徵向量（對應 train/features.py state_to_vector） ─────────────
export function stateToVector(state, spec) {
  const v = [];
  for (const k of spec.numeric) {
    const x = state[k];
    if (x === null || x === undefined) v.push(0, 1);
    else {
      const [mu, sd] = spec.numeric_stats[k];
      v.push((Number(x) - mu) / sd, 0);
    }
  }
  for (const [k, vals] of Object.entries(spec.categorical)) for (const val of vals) v.push(state[k] === val ? 1 : 0);
  for (const k of spec.boolean) v.push(state[k] ? 1 : 0);
  const h = state.hour_of_day ?? 12;
  v.push(Math.sin((2 * Math.PI * h) / 24), Math.cos((2 * Math.PI * h) / 24));
  return Float32Array.from(v);
}

// ───────────── BERT WordPiece 斷詞器（bge-small-zh / bert-base-chinese 規則） ─────────────
const isCJK = (cp) =>
  (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x20000 && cp <= 0x2a6df) ||
  (cp >= 0x2a700 && cp <= 0x2b73f) || (cp >= 0x2b740 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf) ||
  (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f);
const isPunct = (ch) => {
  const cp = ch.codePointAt(0);
  if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) return true;
  return /\p{P}/u.test(ch);
};
const isControl = (ch) => (ch === "\t" || ch === "\n" || ch === "\r" ? false : /\p{Cc}|\p{Cf}/u.test(ch));

export class WordPieceTokenizer {
  constructor(vocabText, { lowercase = true, maxLen = 48 } = {}) {
    this.vocab = new Map();
    vocabText.split("\n").forEach((t, i) => { if (t !== "" || i === 0) this.vocab.set(t, i); });
    this.lowercase = lowercase;
    this.maxLen = maxLen;
    this.unk = this.vocab.get("[UNK]");
  }

  basic(text) {
    let out = "";
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (cp === 0 || cp === 0xfffd || isControl(ch)) continue;
      if (/\s/u.test(ch)) out += " ";
      else if (isCJK(cp)) out += ` ${ch} `;
      else out += ch;
    }
    const tokens = [];
    for (let w of out.trim().split(/\s+/)) {
      if (!w) continue;
      if (this.lowercase) w = w.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
      let cur = "";
      for (const ch of w) {
        if (isPunct(ch)) { if (cur) tokens.push(cur); tokens.push(ch); cur = ""; }
        else cur += ch;
      }
      if (cur) tokens.push(cur);
    }
    return tokens;
  }

  wordpiece(word) {
    if ([...word].length > 100) return [this.unk];
    const ids = [];
    let start = 0;
    const chars = [...word];
    while (start < chars.length) {
      let end = chars.length, found = null;
      while (start < end) {
        let sub = chars.slice(start, end).join("");
        if (start > 0) sub = "##" + sub;
        if (this.vocab.has(sub)) { found = this.vocab.get(sub); break; }
        end--;
      }
      if (found === null) return [this.unk];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  encode(text) {
    let ids = [];
    for (const t of this.basic(text)) ids.push(...this.wordpiece(t));
    ids = ids.slice(0, this.maxLen - 2);
    ids = [this.vocab.get("[CLS]"), ...ids, this.vocab.get("[SEP]")];
    return { ids, unk: ids.filter((i) => i === this.unk).length };
  }
}

// ───────────── App 排序規則層 ─────────────
export const URGENT_IDS = ["SENSE_AIRHUNGER", "SENSE_PALP", "SENSE_CHESTPAIN"];

/**
 * scores：模型對 129 個答案的分數（answerIds 順序）
 * 規則層：
 *  1. 不適用此病人 → 移除
 *  2. 範圍限制（病人主動模式的大類按鈕）
 *  3. 危急症狀規則加權 ≥3 → 置頂（安全規則，不依賴模型）
 *  4. 壓低（禁食時的食物等）→ 在最相關的一批答案內排到後面並標示原因
 */
export function rankAnswers({ scores, answerIds, answers, ev, scope = null, pinUrgent = true, window = 12 }) {
  const byId = Object.fromEntries(answers.map((a) => [a.id, a]));
  const items = [];
  answerIds.forEach((id, i) => {
    const a = byId[id];
    if (!a) return;
    if (ev.suppressed[id] === "不適用此病人") return;
    if (scope && !scope.includes(a.category)) return;
    const urgentPinned = pinUrgent && URGENT_IDS.includes(id) && (ev.boost[id] || 0) >= 3;
    const supp = ev.suppressed[id] || null;
    items.push({
      ...a, score: scores[i], urgentPinned, suppressedNote: supp,
      reasons: (ev.reasons[id] || []).map((r) => r.text),
      tier: urgentPinned ? 0 : supp ? 2 : 1,
    });
  });
  // 先依模型分數取「最相關的一批」（window 個），只在這批內把壓低項目排後面。
  // 例：禁食病人被問「想吃什麼」→ 前幾名仍是食物（標示「禁食中」），不會被無關選項取代。
  items.sort((x, y) => y.score - x.score);
  const head = items.slice(0, window), tail = items.slice(window);
  const bySafety = (x, y) => x.tier - y.tier || y.score - x.score;
  const pinned = tail.filter((a) => a.urgentPinned);
  return [...pinned, ...head.sort(bySafety), ...tail.filter((a) => !a.urgentPinned).sort(bySafety)];
}

// 模型尚未載入時的備援排序：只用規則加權＋關鍵字判斷類別
const KEYWORDS = [
  [/吃|餐|喝|飲料|牛奶|果汁/, ["FOOD"]],
  [/哪裡|哪邊|什麼地方|部位|哪個地方/, ["BODY"]],
  [/感覺|覺得|怎麼樣|如何|舒服/, ["SENSE"]],
  [/找誰|誰|叫誰/, ["PERSON"]],
  [/需要|幫你|做什麼|幹嘛|什麼事/, ["NEED", "SENSE"]],
  [/心情|害怕|習慣/, ["SOCIAL"]],
  [/會不會|要不要|嗎|有沒有|是不是|好不好|痛不痛|冷不冷|熱不熱/, ["YN"]],
];
export function fallbackScores(text, answerIds, answers, ev) {
  let cats = null;
  for (const [re, c] of KEYWORDS) if (re.test(text)) { cats = c; break; }
  const byId = Object.fromEntries(answers.map((a) => [a.id, a]));
  return answerIds.map((id) => {
    const inScope = !cats || cats.includes(byId[id].category);
    return inScope ? 1 + (ev.boost[id] || 0) * 0.5 : 0;
  });
}
