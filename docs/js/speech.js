// 語音：Web Speech API（瀏覽器內建，免費、不需金鑰）
// 語音辨識（醫護說話 → 文字）目前以 Chrome / Edge 支援最完整；語音合成（病人選的句子唸出來）各瀏覽器都可用。

let ctx = null;
const SR = globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition;
export const asrSupported = Boolean(SR);

// 簡體 → 繁體（台灣）：部分環境的 Chrome 即使指定台灣中文，仍可能回傳簡體字
// 使用 OpenCC（opencc-js），第一次載入後由 Service Worker 快取，可離線使用
const OPENCC_URL = "https://cdn.jsdelivr.net/npm/opencc-js@1.0.5/dist/umd/cn2t.js";
let s2t = (t) => t;
export async function loadTraditionalConverter() {
  try {
    if (!globalThis.OpenCC) {
      await new Promise((res, rej) => {
        const el = document.createElement("script");
        el.src = OPENCC_URL; el.onload = res; el.onerror = rej;
        document.head.appendChild(el);
      });
    }
    s2t = globalThis.OpenCC.Converter({ from: "cn", to: "tw" });
  } catch (e) {
    console.warn("繁簡轉換載入失敗，語音辨識結果維持原樣", e);
  }
}
export const toTraditional = (t) => s2t(t);

export function listen({ onInterim, onFinal, onError, onEnd }) {
  if (!SR) { onError?.("此瀏覽器不支援語音辨識，請改用文字輸入（建議使用 Chrome）"); return null; }
  const rec = new SR();
  rec.lang = "cmn-Hant-TW"; // Chrome 的「中文（台灣，繁體）」代碼
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  rec.continuous = false;
  rec.onresult = (e) => {
    let interim = "", final = "";
    for (const r of e.results) (r.isFinal ? (final += r[0].transcript) : (interim += r[0].transcript));
    if (final) onFinal?.(s2t(final.trim())); else onInterim?.(s2t(interim));
  };
  rec.onerror = (e) => onError?.(e.error === "not-allowed" ? "麥克風權限被拒絕，請在網址列允許麥克風" : `語音辨識錯誤：${e.error}`);
  rec.onend = () => onEnd?.();
  rec.start();
  return rec;
}

// ───────────── 語音合成：病人與系統（醫護端）使用不同聲音 ─────────────
// 依作業系統可用的中文語音自動挑選：
//   病人：依性別挑男聲／女聲，依年齡調整語速與音高（高齡較慢、較低）
//   系統追問：挑與病人不同的聲音，並在問題前加提示音，避免角色混淆
const FEMALE = /hanhan|yating|hsiaochen|hsiaoyu|huihui|xiaoxiao|xiaoyi|xiaohan|xiaomo|xiaorui|meijia|mei-jia|tingting|ting-ting|sinji|sin-ji|hiugaai|hiumaan|google|female|女/i;
const MALE = /zhiwei|yunjhe|kangkang|yunyang|yunxi|yunjian|yunze|danny|wanlung|male|男/i;
let voices = [];
function loadVoices() {
  const order = (v) => (/zh[-_]TW|Hant/i.test(v.lang) ? 0 : /zh[-_]CN|cmn/i.test(v.lang) ? 1 : 2);
  voices = speechSynthesis.getVoices().filter((v) => /^zh|^cmn|^yue/i.test(v.lang)).sort((a, b) => order(a) - order(b));
}
const genderOf = (v) => (MALE.test(v.name) ? "M" : FEMALE.test(v.name) ? "F" : "?");
if (globalThis.speechSynthesis) {
  loadVoices();
  speechSynthesis.onvoiceschanged = loadVoices;
}

/** 依病人年齡、性別挑聲音與音色參數（瀏覽器的語音有限，以「盡量貼近」為原則） */
export function patientVoice({ age = 60, sex = "M" } = {}) {
  const exact = voices.find((v) => genderOf(v) === sex);
  const voice = exact || voices[0] || null;
  let pitch = 1, rate = 0.95;
  if (!exact) pitch = sex === "M" ? 0.6 : 1.35;       // 沒有同性別語音：用音高模擬
  else pitch = sex === "M" ? 0.9 : 1.05;
  if (age >= 75) { rate = 0.82; pitch *= 0.88; }       // 高齡：較慢、較低沉
  else if (age >= 60) { rate = 0.88; pitch *= 0.94; }
  else if (age < 40) { rate = 1.0; pitch *= 1.06; }    // 年輕：較快、較明亮
  return { voice, pitch, rate, desc: `${voice ? voice.name : "預設語音"}（${sex === "M" ? "男" : "女"}，${age} 歲${exact ? "" : "，以音高模擬"}）` };
}

/** 系統追問的聲音：盡量與病人不同（不同語音或明顯不同的音高），語氣平穩 */
export function systemVoice(patient) {
  const other = voices.find((v) => v !== patient.voice && genderOf(v) !== genderOf(patient.voice || {}))
    || voices.find((v) => v !== patient.voice) || patient.voice;
  const same = other === patient.voice;
  return { voice: other, pitch: same ? (patient.pitch < 1 ? 1.45 : 0.75) : 1.05, rate: 1.0,
           desc: `${other ? other.name : "預設語音"}${same ? "（與病人同語音，以音高區分）" : ""}` };
}

function utter(text, v) {
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "zh-TW";
  if (v.voice) u.voice = v.voice;
  u.pitch = Math.max(0, Math.min(2, v.pitch));
  u.rate = v.rate;
  return u;
}

/** 病人回答：中斷目前的語音，直接播放 */
export function speakPatient(text, profile) {
  if (!globalThis.speechSynthesis) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(utter(text, patientVoice(profile)));
}

/** 系統追問：排在病人回答之後，先播放提示音再唸問題 */
export function speakSystem(text, profile) {
  if (!globalThis.speechSynthesis) return;
  const pv = patientVoice(profile);
  const u = utter(text, systemVoice(pv));
  const lead = utter("", pv); // 空白語句：等病人語音播完後觸發提示音
  lead.onend = () => { try { chime(); } catch { /* 音訊未啟用 */ } };
  speechSynthesis.speak(lead);
  speechSynthesis.speak(u);
}

/** 相容舊呼叫 */
export function speak(text, { queue = false, profile } = {}) {
  return queue ? speakSystem(text, profile) : speakPatient(text, profile);
}

function chime() {
  ctx ||= new (globalThis.AudioContext || globalThis.webkitAudioContext)();
  for (const [t, f] of [[0, 660], [0.16, 990]]) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = f; o.type = "triangle";
    g.gain.setValueAtTime(0.0001, ctx.currentTime + t);
    g.gain.exponentialRampToValueAtTime(0.12, ctx.currentTime + t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + t + 0.15);
    o.connect(g).connect(ctx.destination);
    o.start(ctx.currentTime + t); o.stop(ctx.currentTime + t + 0.16);
  }
}

// 緊急提示音（WebAudio，不需音檔）
let timer = null;
export function startAlarm() {
  ctx ||= new (globalThis.AudioContext || globalThis.webkitAudioContext)();
  const beep = () => {
    for (const [t, f] of [[0, 880], [0.22, 660]]) {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = f; o.type = "sine";
      g.gain.setValueAtTime(0.0001, ctx.currentTime + t);
      g.gain.exponentialRampToValueAtTime(0.25, ctx.currentTime + t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + t + 0.2);
      o.connect(g).connect(ctx.destination);
      o.start(ctx.currentTime + t); o.stop(ctx.currentTime + t + 0.21);
    }
  };
  stopAlarm(); beep(); timer = setInterval(beep, 1200);
}
export function stopAlarm() { if (timer) clearInterval(timer); timer = null; }
