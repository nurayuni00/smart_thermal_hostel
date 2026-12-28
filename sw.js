// Smart Thermal - service worker (a background script the browser runs for the installed app).
// Rules:
//  1) The app "shell" (page, manifest, icons) is saved so the app opens even with no internet.
//  2) The two CDN libraries the page needs (Tailwind, Chart.js) are saved too, so styling and charts still load offline.
//  3) Live data and chat calls (your Render backend, Firebase, Telegram) are NEVER touched or saved.
const CACHE = "smart-thermal-v1";
const SHELL = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./icon-192.png",
  "./icon-512.png",
  "./icon-maskable-512.png",
  "./apple-touch-icon.png",
];
const CDN = [
  "https://cdn.tailwindcss.com/3.4.17",
  "https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE).then(async (cache) => {
      await cache.addAll(SHELL);
      // CDN files are fetched "no-cors"; failing to save them must not block installation.
      await Promise.all(
        CDN.map((url) => fetch(url, { mode: "no-cors" }).then((res) => cache.put(url, res)).catch(() => {}))
      );
    })
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);

  // CDN libraries: cache first (they are pinned to exact versions, so they never change)
  if (CDN.includes(req.url)) {
    event.respondWith(caches.match(req.url).then((hit) => hit || fetch(req)));
    return;
  }

  // Our own files: network first (so teammates' updates show up), cache as backup when offline
  if (url.origin === self.location.origin) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(req, copy));
          return res;
        })
        .catch(() => caches.match(req, { ignoreSearch: true }).then((hit) => hit || caches.match("./index.html")))
    );
  }
  // everything else (Render backend, Firebase, Telegram): do nothing, the browser handles it normally
});
