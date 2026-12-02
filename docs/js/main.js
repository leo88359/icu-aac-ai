import { evaluate, stateToVector, WordPieceTokenizer, rankAnswers, fallbackScores, URGENT_IDS } from "./engine.js";
import { initialState, applyEvent, derive, EVENTS, SLIDERS, LABELS } from "./simulator.js";
import { Ranker } from "./model.js";
import { listen, speakPatient, speakSystem, patientVoice, systemVoice, startAlarm, stopAlarm, asrSupported, loadTraditionalConverter, toTraditional } from "./speech.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const SHOW_TOP = 6;
const FOLLOWUP_RE = /那裡|那邊|那個|多嚴重|嚴不嚴重|哪一種|比較好|什麼感覺|怎麼了|怎樣|好一點/;
const EXAMPLES = ["你哪裡不舒服？", "你找我有什麼事？", "會不會痛？", "早餐想吃什麼？", "要不要抽痰？", "你想找誰？", "你現在覺得怎麼樣？"];

const app = {
  data: null, spec: null, tok: null, ranker: new Ranker(),
  case: null, state: null, mode: "caregiver",
  prev: null,          // 上一輪病人選的答案（多輪追問）
  last: null,          // 最近一次查詢（監視器變動時重新排序）
  patientBtn: null,
};

// ─────────────────────── 載入 ───────────────────────
async function boot() {
  const get = (p) => fetch(p).then((r) => r.json());
  const [answers, rules, cases, buttons, bodySense, spec, vocab] = await Promise.all([
    get("data/answers.json"), get("data/rules.json"), get("data/cases.json"),
    get("data/patient_buttons.json"), get("data/body_sense.json"),
    get("model/feature_spec.json"), fetch("model/vocab.txt").then((r) => r.text()),
  ]);
  app.data = { answers: answers.answers, categories: answers.categories, rules, cases, buttons, bodySense };
  app.spec = spec;
  app.tok = new WordPieceTokenizer(vocab, { maxLen: spec.max_len || 48 });
  buildStaticUI();
  newCase();
  loadModel();
  loadTraditionalConverter();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
}

async function loadModel() {
  const el = $("modelStatus");
  try {
    await app.ranker.load("model/model_int8.onnx", app.spec.feature_names.length, (m) => (el.textContent = m));
    el.textContent = "✓ AI 模型就緒（離線運算）";
    el.className = "model-status ready";
    rerun();
  } catch (e) {
    console.error(e);
    el.textContent = "⚠ 模型載入失敗，暫用規則排序";
    el.className = "model-status err";
  }
}

// ─────────────────────── 病例與監視器 ───────────────────────
function newCase() {
  const cs = app.data.cases;
  app.case = cs[Math.floor(Math.random() * cs.length)];
  resetCase();
}

function resetCase() {
  app.state = initialState(app.case);
  app.prev = null;
  renderMonitor(); renderPanel(); renderPrevChip();
  logEntry("sys", `新病例：${app.case.narrative}`);
  if (app.mode === "patient") askPatient(app.patientBtn || app.data.buttons[0]);
  else { app.last = null; $("answers").innerHTML = ""; $("moreWrap").hidden = true; $("questionLine").innerHTML = '<small>按麥克風或點選下方範例問句開始</small>'; }
}

function vital(cls, k, v, unit = "", abn = false) {
  return `<div class="vt ${cls}${abn ? " abn" : ""}"><span class="k">${k}</span><span class="v">${v}<small>${unit}</small></span></div>`;
}

function renderMonitor() {
  const s = app.state, c = app.case;
  $("caseChip").innerHTML = `<b>${esc(c.diagnosis)}</b><br>${c.age} 歲 ${c.sex === "M" ? "男" : "女"}｜${c.department}｜${LABELS.airway[s.airway]} 第 ${s.days_intubated} 天｜${LABELS.diet_order[s.diet_order]}`;
  const vent = s.ppeak === null ? `${s.vent_mode} FiO₂ ${s.fio2}` : `${s.vent_mode} ${s.fio2} / ${s.peep}`;
  $("vitals").innerHTML = [
    vital("hr", "HR", s.hr, "", s.hr >= 120),
    vital("spo2", "SpO₂", s.spo2, `% ${s.d_spo2 < 0 ? "↓" + -s.d_spo2 : ""}`, s.spo2 < 90 || s.d_spo2 <= -4),
    vital("rr", "RR", s.rr, "", s.rr >= 28),
    vital("bp", "BP", `${s.sbp}`, `(${s.map})`, s.sbp < 90 || s.map < 65),
    vital("t", "T", s.temp, "°C", s.temp >= 38.3 || s.temp <= 36),
    vital("vent", "Vent", vent, s.ppeak === null ? "" : ` Pk ${s.ppeak}`, s.d_ppeak >= 5),
    vital("cpot", "CPOT", s.cpot, "/8", s.cpot >= 3),
    s.vent_alarm !== "none" ? vital("alarm abn", "警報", LABELS.vent_alarm[s.vent_alarm]) : "",
  ].join("");
  const pv = patientVoice(voiceProfile());
  $("narrative").textContent = `${c.narrative}　🔊 病人語音：${pv.desc}；系統追問：${systemVoice(pv).desc}`;
  $("camBanner").hidden = s.cam_icu === "negative";
}

function renderPanel() {
  const s = app.state;
  $("sliders").innerHTML = SLIDERS.filter((d) => s[d.key] !== null).map((d) => `
    <div class="slider"><label><span>${d.label}</span><b id="sv_${d.key}">${s[d.key]} ${d.unit}</b></label>
    <input type="range" data-key="${d.key}" min="${d.min}" max="${d.max}" step="${d.step}" value="${s[d.key]}"></div>`).join("");
  const sel = (key, opts) => `<label>${{ diet_order: "飲食", secretion: "痰量", vent_alarm: "呼吸器警報", cam_icu: "CAM-ICU" }[key]}
    <select data-key="${key}">${Object.entries(opts).map(([v, l]) => `<option value="${v}"${s[key] === v ? " selected" : ""}>${l}</option>`).join("")}</select></label>`;
  const chk = (key, label) => `<label><input type="checkbox" data-key="${key}"${s[key] ? " checked" : ""}> ${label}</label>`;
  $("toggles").innerHTML = [
    sel("diet_order", LABELS.diet_order), sel("secretion", LABELS.secretion), sel("vent_alarm", LABELS.vent_alarm),
    sel("cam_icu", { negative: "陰性（清醒）", positive: "陽性（譫妄）" }),
    chk("restrained", "約束中"), chk("family_visited_today", "今日家屬已探視"),
  ].join("");
}

let rerunTimer = null;
function onStateChanged() {
  derive(app.state); renderMonitor();
  clearTimeout(rerunTimer); rerunTimer = setTimeout(rerun, 200);
}

// ─────────────────────── 查詢與排序 ───────────────────────
async function rank(text, { scope = null } = {}) {
  const ev = evaluate(app.state, app.data.rules, app.data.answers);
  const ids = app.spec.answer_ids;
  let scores, ms = null, unk = 0;
  if (app.ranker.ready) {
    const enc = app.tok.encode(text); unk = enc.unk;
    const r = await app.ranker.score(enc.ids, stateToVector(app.state, app.spec));
    scores = r.scores; ms = r.ms;
  } else {
    scores = fallbackScores(text, ids, app.data.answers, ev);
  }
  return { items: rankAnswers({ scores, answerIds: ids, answers: app.data.answers, ev, scope }), ms, unk, ev };
}

async function runQuery(q) {
  app.last = q;
  const modelText = q.prev ? `${q.text}［上一輪：${q.prev.label}］` : q.text;
  let { items, ms } = await rank(modelText, { scope: q.scope });
  if (app.last !== q) return; // 已有更新的查詢
  // 多輪追問：把選項組成有主詞的完整句子（例：「我的胸口覺得悶悶的。」）
  if (q.compose) items = items.map((a) => ({ ...a, text: q.compose(a) }));
  // 多輪追問：與上一輪部位相關的選項放主畫面，其餘移到「更多選項」
  let mainCount = SHOW_TOP;
  if (q.prefer) {
    const pref = items.filter((a) => a.urgentPinned || q.prefer.includes(a.id));
    items = [...pref, ...items.filter((a) => !pref.includes(a))];
    mainCount = Math.min(SHOW_TOP, pref.length);
  }
  $("questionLine").innerHTML = `${esc(q.title)}<small>${q.prev ? `接續上一輪：${esc(q.prev.label)}｜` : ""}${app.ranker.ready ? `AI 排序 ${ms.toFixed(0)} ms` : "規則排序（模型未就緒）"}</small>`;
  renderAnswers(items, mainCount);
}

function rerun() { if (app.last) runQuery(app.last); }

function tile(a, i, small = false) {
  const cls = ["ans", a.urgentPinned ? "urgent" : "", a.suppressedNote ? "supp" : ""].join(" ");
  const why = a.reasons.length ? `<span class="why">AI 理由：${esc(a.reasons[0])}</span>` : "";
  const tag = a.suppressedNote ? `<span class="tag">${esc(a.suppressedNote)}</span>` : "";
  return `<button class="${cls}" data-id="${a.id}">${!small && !a.urgentPinned ? `<span class="rank">${i + 1}</span>` : ""}
    <span class="label">${esc(a.label)}</span><span class="text">${esc(a.text)}</span>${tag}${small ? "" : why}</button>`;
}

function renderAnswers(items, mainCount = SHOW_TOP) {
  const main = items.slice(0, mainCount);
  const rest = items.slice(mainCount);
  $("answers").innerHTML = main.map((a, i) => tile(a, i)).join("");
  // 「更多選項」只放第二批（模型分數接下來最高的幾個），其餘收在「其他選項」
  const second = rest.slice(0, SHOW_TOP), others = rest.slice(SHOW_TOP);
  $("moreAnswers").innerHTML = second.map((a, i) => tile(a, i, true)).join("");
  $("allAnswers").innerHTML = others.map((a, i) => tile(a, i, true)).join("");
  $("moreWrap").hidden = rest.length === 0;
  $("moreAnswers").hidden = true; $("allAnswers").hidden = true; $("btnAll").hidden = true;
  $("btnMore").textContent = `更多選項（${second.length}）▾`;
  $("btnAll").textContent = `其他選項（${others.length}）▾`;
  app.othersCount = others.length;
  app.itemsById = Object.fromEntries(items.map((a) => [a.id, a]));
}

const voiceProfile = () => ({ age: app.state?.age ?? 60, sex: app.state?.sex ?? "M" });

// 語音辨識結果確認：送出才會排序與記錄；辨識錯誤可直接刪除，不留任何紀錄
function showAsrConfirm(text) {
  $("askInput").value = text;
  $("asrText").textContent = text;
  $("asrConfirm").hidden = false;
}
function hideAsrConfirm() { $("asrConfirm").hidden = true; }

// 醫護提問
function askCaregiver(text) {
  hideAsrConfirm();
  text = toTraditional(text.trim()); // 文字輸入也統一轉成繁體（模型以繁體中文訓練）
  if (!text) return;
  const usePrev = app.prev && FOLLOWUP_RE.test(text) && Date.now() - app.prev.at < 120000;
  logEntry("q", text);
  runQuery({ text, title: `醫護：「${text}」`, prev: usePrev ? app.prev : null, scope: null });
  $("askInput").value = "";
}

// 病人主動
function askPatient(btn) {
  app.patientBtn = btn;
  document.querySelectorAll("#patientCats button").forEach((b) => b.classList.toggle("active", b.dataset.id === btn.id));
  runQuery({ text: btn.text, title: `${btn.label}：AI 建議你現在可能想說`, prev: null, scope: btn.scope });
}

// 病人點選答案
const stripEnd = (t) => t.replace(/[。！!？?]+$/, "");
// 病人的第一人稱句子 → 系統追問用的第二人稱（我的胸口 → 你的胸口；我覺得 → 你覺得）
const toYou = (t) => t.replace(/^我的/, "你的").replace(/^我/, "你");
// 系統自動追問：醫護此時沒有開口，由系統把問題唸給病人聽（排在病人回答的語音之後）
function askAloud(q) {
  speakSystem(q, voiceProfile());
  logEntry("auto", q);
}
const LOCAL_SENSES = ["SENSE_PAIN", "SENSE_ITCH", "SENSE_SORE", "SENSE_NUMB", "SENSE_BLOAT", "SENSE_DIZZY", "SENSE_TIGHT"];

function choose(id) {
  const a = app.itemsById?.[id] || app.data.answers.find((x) => x.id === id);
  if (!a) return;
  // 部位單獨唸出「我的胸口。」語意不完整 → 改為「我的胸口不舒服。」
  const sentence = a.category === "BODY" && a.follow_up === "SENSE" ? `${stripEnd(a.text)}不舒服。` : a.text;
  speakPatient(sentence, voiceProfile());
  const urgent = URGENT_IDS.includes(id) || id === "LEVEL_SEVERE";
  logEntry("a", sentence, urgent);
  toast(`🔊 ${sentence}`);
  if (urgent) showAlert(a.label);
  app.prev = { id, label: a.label, at: Date.now() };
  renderPrevChip();
  // 多輪逐步收斂：部位 → 感受 → 程度 / 疼痛分數，每一層都組成有主詞的完整句子
  app.painContext = stripEnd(a.text);
  if (a.follow_up === "PAIN_SCALE") {
    const q = `${toYou(app.painContext)}，有多痛？請選 0 到 10 分。`;
    askAloud(q);
    return setTimeout(() => openPain(q), 600);
  }
  if (a.follow_up === "SENSE") {
    const body = stripEnd(a.text); // 例：我的胸口
    const q = `${toYou(body)}是什麼樣的感覺？`; // 例：你的胸口是什麼樣的感覺？
    askAloud(q);
    return setTimeout(() => runQuery({
      text: "那裡是什麼樣的感覺", title: q, prev: app.prev, scope: ["SENSE"],
      // 只放與該部位相關的感受；危急症狀只有在臨床規則觸發時（urgentPinned）才會置頂
      prefer: app.data.bodySense[a.id] || [],
      // 局部感受接部位（我的胸口覺得悶悶的）；全身性感受用「我」當主詞（我覺得很喘）
      compose: (s) => (LOCAL_SENSES.includes(s.id) ? `${body}${s.text}` : s.text.startsWith("覺得") ? `我${s.text}` : s.text),
    }), 600);
  }
  if (a.follow_up === "LEVEL") {
    const base = stripEnd(a.text); // 例：我的胸口覺得悶悶的
    const q = `${toYou(base)}，有多嚴重？`; // 例：你的胸口覺得悶悶的，有多嚴重？
    askAloud(q);
    return setTimeout(() => runQuery({
      text: "有多嚴重", title: q, prev: app.prev, scope: ["LEVEL"],
      compose: (l) => `${base}，${l.text}`,
    }), 600);
  }
}

function renderPrevChip() {
  const el = $("prevChip");
  if (!app.prev || app.mode !== "caregiver") { el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `上一輪病人回答：<b>${esc(app.prev.label)}</b>（追問「那裡怎麼了」時 AI 會參考）<button aria-label="清除">✕</button>`;
  el.querySelector("button").onclick = () => { app.prev = null; renderPrevChip(); };
}

// ─────────────────────── 疼痛量表、警示、紀錄 ───────────────────────
function openPain(question = "現在有多痛？") {
  $("painDialog").querySelector("h2").textContent = question;
  $("painDialog").showModal();
}
function choosePain(n) {
  $("painDialog").close();
  const ctx = app.painContext && /痛/.test(app.painContext) ? app.painContext : null; // 例：我的胸口覺得痛痛的
  const text = n === 0 ? "我現在不痛。" : ctx ? `${ctx}，大概 ${n} 分。` : `我的疼痛大概是 ${n} 分。`;
  app.painContext = null;
  speakPatient(text, voiceProfile()); logEntry("a", text, n >= 7); toast(`🔊 ${text}`);
  if (n >= 7) showAlert(`疼痛 ${n} 分`);
}

function showAlert(label) {
  $("alertText").textContent = label;
  $("alertOverlay").hidden = false;
  try { startAlarm(); } catch { /* 瀏覽器尚未允許音訊 */ }
}

function logEntry(kind, text, urgent = false) {
  const li = document.createElement("li");
  li.className = `${kind}${urgent ? " urgent" : ""}`;
  const t = new Date().toLocaleTimeString("zh-TW", { hour: "2-digit", minute: "2-digit" });
  const who = { q: "醫護", a: "病人", sys: "系統", auto: "系統追問" }[kind];
  li.innerHTML = `<time>${t} ${who}</time>${esc(text)}`;
  if (kind === "q") { // 已送出的醫護提問若是辨識錯誤，也可以從紀錄刪除
    const del = document.createElement("button");
    del.className = "log-del"; del.title = "辨識錯誤，刪除這筆"; del.textContent = "✕";
    del.onclick = () => { li.remove(); if (app.last && app.last.text === text) clearAnswers(); };
    li.appendChild(del);
  }
  $("log").prepend(li);
}

let toastTimer;
function toast(msg) {
  const el = $("toast"); el.textContent = msg; el.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (el.hidden = true), 2200);
}

// ─────────────────────── 事件綁定 ───────────────────────
function buildStaticUI() {
  $("examples").innerHTML = EXAMPLES.map((e) => `<button>${e}</button>`).join("");
  $("examples").onclick = (e) => { if (e.target.tagName === "BUTTON") askCaregiver(e.target.textContent); };

  const icons = { pi_home: "⭐", pi_uncomfortable: "🤕", pi_want: "🙏", pi_person: "👥", pi_mood: "💬" };
  const names = { pi_home: "建議", pi_uncomfortable: "身體不舒服", pi_want: "我想要", pi_person: "找人", pi_mood: "心情" };
  app.data.buttons.forEach((b) => (b.label = names[b.id]));
  $("patientCats").innerHTML = app.data.buttons.map((b) => `<button data-id="${b.id}"><span>${icons[b.id]}</span>${b.label}</button>`).join("");
  $("patientCats").onclick = (e) => {
    const btn = e.target.closest("button"); if (!btn) return;
    askPatient(app.data.buttons.find((b) => b.id === btn.dataset.id));
  };

  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => setMode(t.dataset.mode)));
  $("askForm").onsubmit = (e) => { e.preventDefault(); askCaregiver($("askInput").value); };
  $("btnAsrSend").onclick = () => askCaregiver($("askInput").value);
  $("btnAsrDel").onclick = () => { $("askInput").value = ""; hideAsrConfirm(); toast("已刪除辨識結果，請重新說一次"); };

  let rec = null;
  $("btnMic").onclick = () => {
    if (rec) { rec.stop(); return; }
    $("btnMic").classList.add("listening");
    rec = listen({
      onInterim: (t) => ($("askInput").value = t),
      onFinal: (t) => showAsrConfirm(t), // 先讓醫護確認辨識結果，錯了可刪除、不會留下紀錄
      onError: (m) => toast(m),
      onEnd: () => { rec = null; $("btnMic").classList.remove("listening"); },
    });
    if (!rec) $("btnMic").classList.remove("listening");
  };
  if (!asrSupported) $("btnMic").title = "此瀏覽器不支援語音辨識，請用文字輸入";

  const pick = (e) => { const b = e.target.closest(".ans"); if (b) choose(b.dataset.id); };
  $("answers").onclick = pick; $("moreAnswers").onclick = pick; $("allAnswers").onclick = pick;
  $("btnMore").onclick = () => {
    const m = $("moreAnswers"); m.hidden = !m.hidden;
    $("btnAll").hidden = m.hidden || !app.othersCount;
    if (m.hidden) $("allAnswers").hidden = true;
  };
  $("btnAll").onclick = () => { const a = $("allAnswers"); a.hidden = !a.hidden; };
  document.querySelectorAll("[data-quick]").forEach((b) => (b.onclick = () => choose(b.dataset.quick)));
  $("btnPain").onclick = () => { app.painContext = null; openPain(); };

  const colors = ["#2f9e6b", "#4aa66a", "#73b062", "#9bb957", "#c3bf4c", "#e0b443", "#e89a3c", "#ea7d36", "#e35d32", "#d63f2f", "#b5262a"];
  $("painScale").innerHTML = colors.map((c, i) => `<button style="background:${c}" data-n="${i}">${i}</button>`).join("");
  $("painScale").onclick = (e) => { const b = e.target.closest("button"); if (b) choosePain(Number(b.dataset.n)); };
  $("btnPainClose").onclick = () => $("painDialog").close();
  $("btnAck").onclick = () => { stopAlarm(); $("alertOverlay").hidden = true; logEntry("sys", "醫護已確認緊急狀況"); };

  // 監視器
  $("btnExpand").onclick = () => {
    const p = $("monitorPanel"); p.hidden = !p.hidden;
    $("btnExpand").textContent = p.hidden ? "⚙︎ 調整 ▾" : "⚙︎ 收合 ▴";
  };
  $("btnNewCase").onclick = newCase;
  $("btnReset").onclick = resetCase;
  $("events").innerHTML = EVENTS.map((e) => `<button data-ev="${e.id}">${e.icon} ${e.label}</button>`).join("");
  $("events").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    applyEvent(app.state, b.dataset.ev); renderPanel(); onStateChanged();
    logEntry("sys", `事件：${b.textContent.trim()}`);
  };
  $("sliders").oninput = (e) => {
    const k = e.target.dataset.key; if (!k) return;
    app.state[k] = Number(e.target.value);
    if (k === "spo2" || k === "hr" || k === "temp") { /* 變化量相對於病例基準值自動計算 */ }
    $(`sv_${k}`).textContent = `${e.target.value} ${SLIDERS.find((d) => d.key === k).unit}`;
    onStateChanged();
  };
  $("toggles").onchange = (e) => {
    const k = e.target.dataset.key; if (!k) return;
    app.state[k] = e.target.type === "checkbox" ? e.target.checked : e.target.value;
    onStateChanged();
  };
}

function clearAnswers() {
  app.last = null; $("answers").innerHTML = ""; $("moreWrap").hidden = true;
  $("questionLine").innerHTML = "<small>按麥克風或點選下方範例問句開始</small>";
}

function setMode(mode) {
  app.mode = mode;
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.mode === mode; t.classList.toggle("active", on); t.setAttribute("aria-selected", on);
  });
  $("paneCaregiver").hidden = mode !== "caregiver";
  $("panePatient").hidden = mode !== "patient";
  renderPrevChip();
  if (mode === "patient") askPatient(app.patientBtn || app.data.buttons[0]);
  else { app.last = null; $("answers").innerHTML = ""; $("moreWrap").hidden = true; $("questionLine").innerHTML = "<small>按麥克風或點選下方範例問句開始</small>"; }
}

boot().catch((e) => { console.error(e); document.body.insertAdjacentHTML("afterbegin", `<div class="banner warn">載入失敗：${esc(e.message)}</div>`); });
