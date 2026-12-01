// App 端病人狀態模擬：由病例基準值建立「當下狀態」，監視器面板的滑桿與事件按鈕會修改它。
// 事件效果與 sim/simulator.py 的 _apply_event 對應（取區間中間值，Demo 時結果可預期）。

export const EVENTS = [
  { id: "desat", label: "血氧下降", icon: "🫁" },
  { id: "high_pressure", label: "呼吸器高壓警報", icon: "🔔" },
  { id: "secretion_buildup", label: "痰液增加", icon: "💧" },
  { id: "tachypnea", label: "呼吸急促", icon: "💨" },
  { id: "low_vt", label: "潮氣量不足", icon: "📉" },
  { id: "fever", label: "發燒", icon: "🌡️" },
  { id: "chills", label: "畏寒顫抖", icon: "🥶" },
  { id: "tachycardia", label: "心跳過快", icon: "💓" },
  { id: "hypotension", label: "低血壓", icon: "⬇️" },
  { id: "st_change", label: "ST 段變化", icon: "📈" },
  { id: "pain_flare", label: "疼痛加劇", icon: "⚡" },
  { id: "analgesic_wearoff", label: "止痛藥效過了", icon: "💊" },
  { id: "turn_due", label: "久未翻身", icon: "🛏️" },
  { id: "abd_distension", label: "腹脹", icon: "🎈" },
  { id: "vomiting", label: "嘔吐", icon: "🤢" },
  { id: "scratching", label: "抓癢", icon: "✋" },
  { id: "constipation", label: "多日未解便", icon: "🚽" },
  { id: "void_due", label: "久未解尿", icon: "💦" },
  { id: "agitation", label: "躁動不安", icon: "😣" },
];

const round = (x, d = 0) => (x === null ? null : Math.round(x * 10 ** d) / 10 ** d);

export function initialState(c, hour = new Date().getHours()) {
  const b = Object.fromEntries(Object.entries(c.baseline).map(([k, [mu]]) => [k, mu]));
  const noVent = ["T-piece", "trach_collar"].includes(c.vent_mode);
  const s = {
    department: c.department, diagnosis: c.diagnosis, age: c.age, sex: c.sex, airway: c.airway,
    days_intubated: c.days_intubated, diet_order: c.diet_order, surgery_site: c.surgery_site,
    post_op_day: c.post_op_day, has_foley: c.has_foley, restrained: c.restrained, days_in_icu: c.days_in_icu,
    vent_mode: c.vent_mode, fio2: c.fio2, peep: noVent ? 0 : c.peep, secretion: c.secretion,
    hr: round(b.hr), spo2: Math.min(100, round(b.spo2)), rr: round(b.rr), sbp: round(b.sbp), temp: round(b.temp, 1),
    d_spo2: 0, d_hr: 0, d_temp: 0, d_ppeak: 0,
    ppeak: noVent ? null : (["PSV", "CPAP"].includes(c.vent_mode) ? 22 : 26), vt: noVent ? null : 450,
    vent_alarm: "none", min_since_suction: 60, min_since_turn: 60, min_since_analgesic: 120,
    cpot: 1, rass: 0, cam_icu: "negative",
    hours_since_void: c.has_foley ? null : 2, days_since_bm: 1, hour_of_day: hour,
    family_visited_today: false, st_change: false, abd_distension: false, vomiting: false, scratching: false,
  };
  s._base = { hr: s.hr, spo2: s.spo2, temp: s.temp, ppeak: s.ppeak };
  return derive(s);
}

// 衍生值：MAP、10 分鐘變化量（相對於病例基準值）
export function derive(s) {
  s.map = Math.round(s.sbp * 0.68 + 8);
  s.d_spo2 = Math.round(s.spo2 - s._base.spo2);
  s.d_hr = Math.round(s.hr - s._base.hr);
  s.d_temp = round(s.temp - s._base.temp, 1);
  s.d_ppeak = s.ppeak === null || s._base.ppeak === null ? 0 : Math.round(s.ppeak - s._base.ppeak);
  return s;
}

export function applyEvent(s, ev) {
  switch (ev) {
    case "desat": s.spo2 = Math.max(70, s._base.spo2 - 7); break;
    case "high_pressure": if (s.ppeak !== null) { s.vent_alarm = "high_pressure"; s.ppeak = s._base.ppeak + 9; } break;
    case "secretion_buildup": s.secretion = "copious"; s.min_since_suction = 200; break;
    case "tachypnea": s.rr = 33; if (["PSV", "CPAP"].includes(s.vent_mode)) s.vent_alarm = "high_rr"; break;
    case "low_vt": if (s.vt !== null) { s.vent_alarm = "low_vt"; s.vt = 260; } break;
    case "fever": s.temp = 38.9; s._base.temp = 38.6; break;
    case "chills": s.temp = 38.8; s._base.temp = 37.8; break;
    case "tachycardia": s.hr = 132; break;
    case "hypotension": s.sbp = 84; break;
    case "st_change": s.st_change = true; break;
    case "pain_flare": s.cpot = 5; break;
    case "analgesic_wearoff": s.min_since_analgesic = 320; s.cpot = Math.max(s.cpot, 3); break;
    case "turn_due": s.min_since_turn = 180; break;
    case "abd_distension": s.abd_distension = true; break;
    case "vomiting": s.vomiting = true; break;
    case "scratching": s.scratching = true; break;
    case "constipation": s.days_since_bm = 4; break;
    case "void_due": if (!s.has_foley) s.hours_since_void = 6; break;
    case "agitation": s.rass = 1; s.hr += 10; break;
  }
  return derive(s);
}

export const SLIDERS = [
  { key: "spo2", label: "SpO₂", unit: "%", min: 70, max: 100, step: 1 },
  { key: "hr", label: "心跳", unit: "bpm", min: 40, max: 180, step: 1 },
  { key: "rr", label: "呼吸", unit: "/min", min: 6, max: 45, step: 1 },
  { key: "sbp", label: "收縮壓", unit: "mmHg", min: 60, max: 200, step: 1 },
  { key: "temp", label: "體溫", unit: "°C", min: 34.5, max: 41, step: 0.1 },
  { key: "fio2", label: "FiO₂", unit: "", min: 0.21, max: 1, step: 0.01 },
  { key: "cpot", label: "CPOT 疼痛", unit: "/8", min: 0, max: 8, step: 1 },
  { key: "min_since_suction", label: "距上次抽痰", unit: "分", min: 0, max: 360, step: 10 },
  { key: "min_since_turn", label: "距上次翻身", unit: "分", min: 0, max: 300, step: 10 },
  { key: "min_since_analgesic", label: "距上次止痛", unit: "分", min: 0, max: 600, step: 10 },
  { key: "hour_of_day", label: "時間", unit: "點", min: 0, max: 23, step: 1 },
];

export const LABELS = {
  airway: { ett: "經口插管", trach: "氣切" },
  diet_order: { NPO: "禁食", tube_feeding: "管灌", clear_liquid: "清流質", full_liquid: "全流質", soft: "軟質", regular: "一般" },
  vent_alarm: { none: "無", high_pressure: "高壓", low_vt: "潮氣量低", high_rr: "呼吸過速", apnea: "窒息", disconnect: "管路脫落" },
  secretion: { none: "無", small: "少", moderate: "中", copious: "多" },
  surgery_site: { none: "無手術", abdomen: "腹部", chest: "胸部", cardiac: "心臟", neuro: "神經", ortho: "骨科", skin_flap: "皮瓣" },
};
