// Service Worker：第一次開啟後快取 App 與 AI 模型，之後可離線使用
const VERSION = "v11";
const SHELL = [
  "./", "index.html", "css/app.css", "manifest.webmanifest", "icons/icon.svg", "icons/icon-192.png",
  "js/main.js", "js/engine.js", "js/simulator.js", "js/model.js", "js/speech.js",
  "data/answers.json", "data/rules.json", "data/cases.json", "data/patient_buttons.json", "data/body_sense.json",
  "model/feature_spec.json", "model/vocab.txt", "model/model_int8.onnx",
];
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;
  const isOrt = url.hostname === "cdn.jsdelivr.net" && /onnxruntime-web|opencc-js/.test(url.pathname);
  const cacheFirst = isOrt || url.pathname.endsWith(".onnx"); // 大檔案：先用快取（更新模型時調整 VERSION）
  if (url.origin !== location.origin && !isOrt) return;
  // App 檔案：先用網路（拿到最新版），失敗再用快取；模型與 ONNX Runtime：先用快取
  e.respondWith((async () => {
    const cache = await caches.open(VERSION);
    if (cacheFirst) {
      const hit = await cache.match(e.request);
      if (hit) return hit;
      const res = await fetch(e.request);
      if (res.ok) cache.put(e.request, res.clone());
      return res;
    }
    try {
      // 一律向伺服器確認最新版（略過瀏覽器 HTTP 快取），更新推上去後重新整理就生效
      const res = e.request.mode === "navigate"
        ? await fetch(e.request.url, { cache: "no-cache" })
        : await fetch(new Request(e.request, { cache: "no-cache" }));
      if (res.ok) cache.put(e.request, res.clone());
      return res;
    } catch {
      return (await cache.match(e.request)) || (await cache.match("index.html"));
    }
  })());
});
