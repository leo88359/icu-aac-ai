// 語音：Web Speech API（瀏覽器內建，免費、不需金鑰）
// 語音辨識（醫護說話 → 文字）目前以 Chrome / Edge 支援最完整；語音合成（病人選的句子唸出來）各瀏覽器都可用。

const SR = globalThis.SpeechRecognition || globalThis.webkitSpeechRecognition;
export const asrSupported = Boolean(SR);

export function listen({ onInterim, onFinal, onError, onEnd }) {
  if (!SR) { onError?.("此瀏覽器不支援語音辨識，請改用文字輸入（建議使用 Chrome）"); return null; }
  const rec = new SR();
  rec.lang = "zh-TW";
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  rec.continuous = false;
  rec.onresult = (e) => {
    let interim = "", final = "";
    for (const r of e.results) (r.isFinal ? (final += r[0].transcript) : (interim += r[0].transcript));
    if (final) onFinal?.(final.trim()); else onInterim?.(interim);
  };
  rec.onerror = (e) => onError?.(e.error === "not-allowed" ? "麥克風權限被拒絕，請在網址列允許麥克風" : `語音辨識錯誤：${e.error}`);
  rec.onend = () => onEnd?.();
  rec.start();
  return rec;
}

let voice = null;
function pickVoice() {
  const vs = speechSynthesis.getVoices();
  voice = vs.find((v) => /zh[-_]TW/i.test(v.lang)) || vs.find((v) => /zh/i.test(v.lang)) || null;
}
if (globalThis.speechSynthesis) {
  pickVoice();
  speechSynthesis.onvoiceschanged = pickVoice;
}

export function speak(text, { rate = 0.95 } = {}) {
  if (!globalThis.speechSynthesis) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "zh-TW";
  if (voice) u.voice = voice;
  u.rate = rate;
  speechSynthesis.speak(u);
}

// 緊急提示音（WebAudio，不需音檔）
let ctx = null, timer = null;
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
