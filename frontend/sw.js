// Minimal service worker: caches the app shell so CineMood can be installed as a PWA on a phone.
const CACHE = "cinemood-v3";
const SHELL = ["/", "/assets/styles.css", "/assets/app.js", "/assets/i18n.js", "/assets/icon.svg", "/manifest.webmanifest"];

self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL))));
self.addEventListener("activate", e => e.waitUntil(
  caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
));
self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (url.pathname.startsWith("/api/") || e.request.method !== "GET") return; // always live
  if (url.origin === location.origin) {
    e.respondWith(fetch(e.request, { cache: "no-cache" }).catch(() => caches.match(e.request, { ignoreSearch: true }).then(r => r || caches.match("/"))));
  }
});
