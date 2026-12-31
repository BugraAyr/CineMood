/* CineMood front-end — vanilla JS single page app (no build step). */
(() => {
  // ------------------------------------------------------------------ state
  const store = {
    get(k, d) { try { const v = localStorage.getItem("cm_" + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem("cm_" + k, JSON.stringify(v)); } catch {} },
  };
  const S = {
    lang: store.get("lang", "tr"),
    region: store.get("region", "TR"),
    profileId: store.get("profile", null),
    mlUser: store.get("mlUser", null),
    mood: store.get("mood", "normal"),
    strategy: "match",
    device: store.get("device", "tv"),
    companion: store.get("companion", "alone"),
    maxRuntime: store.get("maxRuntime", null),
    onlyNew: false,
    hidden: store.get("hidden", []),
    filters: Object.assign({ runtime_mode: "any", genres: [], exclude_genres: [], countries: [], year_from: null, year_to: null, min_rating: null, providers: [], only_watchlist: false, actors: [], directors: [], people_mode: "any", person_scope: "recommend", person_sort: "score" }, store.get("filters", {})),
    weather: null, city: store.get("city", "İstanbul"), useWeather: store.get("useWeather", true),
    discovery: store.get("discovery", "balanced"), seed: null,
    filtersOpen: false, moodCat: "all", partner: store.get("partner", null), providerList: {},
    prompt: "", llmSetupOpen: false, llmProviderDraft: null, localModels: null,
    tvProfileId: store.get("tvProfile", null), tvProfile: null, tvResults: null, mode: "movie",
    health: null, profile: null, results: null, loading: false,
  };
  window.APP_LANG = S.lang;
  if (!Array.isArray(S.filters.actors)) S.filters.actors = [];
  if (!Array.isArray(S.filters.directors)) S.filters.directors = [];
  if (!["any", "all"].includes(S.filters.people_mode)) S.filters.people_mode = "any";
  if (!["recommend", "all"].includes(S.filters.person_scope)) S.filters.person_scope = "recommend";
  if (!["score", "popular", "newest", "oldest"].includes(S.filters.person_sort)) S.filters.person_sort = "score";
  const T = () => I18N[S.lang];
  const $ = (s, el = document) => el.querySelector(s);
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MOOD_EMOJI = {
    funny: "😂", dark_comedy: "🖤", happy: "☀️", cozy: "☕", relaxed: "🛋️", romantic: "💕",
    sad: "🥲", cry: "😭", nostalgic: "📼", inspiring: "🏆", thoughtful: "🤔", mindfuck: "🤯",
    bored: "🕵️", psych_thriller: "🧠", crime_noir: "🕶️", angry: "🔥", excited: "⚡", survival: "🏔️",
    scifi_epic: "🚀", fantasy_world: "🧙", true_story: "📜", epic: "⚔️", scared: "😱", normal: "🎬",
  };
  const MOOD_COLOR = {
    funny: "#f59e0b", dark_comedy: "#a855f7", happy: "#fbbf24", cozy: "#eab308", relaxed: "#34d399", romantic: "#f43f5e",
    sad: "#60a5fa", cry: "#3b82f6", nostalgic: "#fb923c", inspiring: "#facc15", thoughtful: "#a78bfa", mindfuck: "#e879f9",
    bored: "#38bdf8", psych_thriller: "#818cf8", crime_noir: "#cbd5e1", angry: "#ef4444", excited: "#f97316", survival: "#10b981",
    scifi_epic: "#06b6d4", fantasy_world: "#c084fc", true_story: "#d97706", epic: "#ef4444", scared: "#9333ea", normal: "#94a3b8",
  };
  const MOOD_CAT_KEYS = {
    feel: ["funny", "happy", "cozy", "relaxed", "romantic", "sad", "cry", "nostalgic", "inspiring", "thoughtful", "angry", "normal"],
    style: ["dark_comedy", "mindfuck", "bored", "psych_thriller", "crime_noir", "excited", "survival", "scifi_epic", "fantasy_world", "true_story", "epic", "scared"],
  };
  const MOOD_ALIAS = { stressed: "relaxed", adventurous: "excited" };
  if (MOOD_ALIAS[S.mood]) { S.mood = MOOD_ALIAS[S.mood]; store.set("mood", S.mood); }
  if (!I18N[S.lang]?.moods?.[S.mood]) { S.mood = "normal"; store.set("mood", "normal"); }
  const LIFT_MOODS = ["sad", "cry", "bored", "angry", "psych_thriller"];
  const DEVICE_ICON = { phone: "📱", tablet: "📲", desktop: "💻", tv: "📺" };
  const COMP_ICON = { alone: "🙋", partner: "💑", friends: "👯", family: "👨‍👩‍👧" };
  const ALL_GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy", "History",
    "Horror", "Music", "Mystery", "Romance", "Science Fiction", "Thriller", "War", "Western"];
  const COUNTRIES = ["TR", "US", "GB", "FR", "DE", "IT", "ES", "JP", "KR", "IN", "CN", "HK", "SE", "DK", "NO", "IR", "MX", "BR", "AR", "CA", "AU", "RU", "PL", "BE"];
  const flag = cc => cc.replace(/./g, ch => String.fromCodePoint(127397 + ch.charCodeAt(0)));
  const W_ICON = { sunny: "☀️", cloudy: "☁️", rainy: "🌧️", snowy: "❄️", stormy: "⛈️", foggy: "🌫️" };
  async function loadWeather(force) {
    if (S.weather && !force) return S.weather;
    const viaCity = () => api(`/api/weather?${new URLSearchParams({ city: S.city, lang: S.lang })}`);
    try {
      if (!force && window.isSecureContext && navigator.geolocation && !store.get("cityManual", false)) {
        const pos = await new Promise((res, rej) => navigator.geolocation.getCurrentPosition(res, rej, { timeout: 6000, maximumAge: 3600e3 }));
        S.weather = await api(`/api/weather?lat=${pos.coords.latitude}&lon=${pos.coords.longitude}&lang=${S.lang}`);
      } else S.weather = await viaCity();
    } catch { try { S.weather = await viaCity(); } catch { S.weather = null; } }
    return S.weather;
  }
  function weatherChip() {
    const t = T(), w = S.weather;
    if (!S.useWeather) return `<button class="chip" id="wChip">🌡️ ${t.weather_off}</button>`;
    if (!w) return `<button class="chip" id="wChip">🌡️ ${t.weather_label}…</button>`;
    return `<button class="chip" id="wChip" title="${t.weather_use}">${W_ICON[w.kind] || "🌡️"} ${esc(w.place || S.city)} · ${Math.round(w.temp)}°C · ${t.wkinds[w.kind] || ""}</button>`;
  }
  function bindWeatherChip() {
    const chip = $("#wChip"); if (!chip) return;
    chip.onclick = () => {
      const t = T();
      chip.outerHTML = `<span class="chip w-edit"><input id="wCity" value="${esc(S.city)}" placeholder="${t.weather_city_ph}">
        <label class="toggle" style="font-size:12px"><input type="checkbox" id="wUse" ${S.useWeather ? "checked" : ""}><span></span></label>
        <button id="wOk">✓</button></span>`;
      const save = async () => {
        S.useWeather = $("#wUse").checked; store.set("useWeather", S.useWeather);
        const c = $("#wCity").value.trim();
        if (c && c !== S.city) { S.city = c; store.set("city", c); store.set("cityManual", true); S.weather = null; }
        if (S.useWeather) await loadWeather(!S.weather);
        S.results = null; S.tvResults = null; renderDiscover(S.mode);
      };
      $("#wOk").onclick = save; $("#wCity").onkeydown = e => { if (e.key === "Enter") save(); }; $("#wCity").focus();
    };
  }
  const REGIONS = ["TR", "US", "GB", "DE", "FR", "NL", "ES", "IT", "CA", "AU"];

  // ------------------------------------------------------------------ api
  async function api(path, opts = {}) {
    const headers = opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {};
    const key = store.get("key", ""); if (key) headers["X-CineMood-Key"] = key;
    const r = await fetch(path, { ...opts, headers });
    if (!r.ok) {
      let detail = r.statusText; try { detail = (await r.json()).detail; } catch {}
      if (r.status === 401 && detail === "auth_required") showLogin();
      throw new Error(detail);
    }
    return r.json();
  }
  const posterApi = (id, media, size) => `/api/poster/${id}?media=${media || "movie"}${size ? "&size=" + size : ""}`;
  function showLogin(wrong) {
    if (document.getElementById("loginBox")) { if (wrong) document.getElementById("loginErr").style.display = "block"; return; }
    const tr = (S.lang || "tr") === "tr";
    const box = document.createElement("div"); box.id = "loginBox"; box.className = "login-box";
    box.innerHTML = `<form class="glass connect" id="loginForm" style="max-width:380px;width:92vw">
      <h3>🔒 CineMood</h3><p>${tr ? "Bu CineMood sunucusu şifre korumalı." : "This CineMood server is password protected."}</p>
      <input class="input" id="loginKey" type="password" placeholder="${tr ? "şifre" : "password"}" autocomplete="current-password">
      <div class="banner" id="loginErr" style="display:${wrong ? "block" : "none"};margin:0">${tr ? "Şifre yanlış." : "Wrong password."}</div>
      <button class="btn btn-primary">${tr ? "Giriş" : "Sign in"}</button></form>`;
    document.body.appendChild(box);
    document.getElementById("loginForm").onsubmit = async e => {
      e.preventDefault(); const k = document.getElementById("loginKey").value;
      const res = await fetch("/api/auth", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: k }) });
      if (res.ok) { store.set("key", k); location.reload(); } else document.getElementById("loginErr").style.display = "block";
    };
    setTimeout(() => document.getElementById("loginKey").focus(), 50);
  }
  const toast = (msg, action) => {
    const t = $("#toast"); t.textContent = msg;
    if (action) { const b = document.createElement("button"); b.className = "toast-btn"; b.textContent = action.label;
      b.onclick = () => { t.classList.remove("show"); action.run(); }; t.appendChild(b); }
    t.classList.add("show"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), action ? 6000 : 2800);
  };
  const errMsg = e => T()[e.message] || `${T().error}: ${e.message}`;

  // ------------------------------------------------------------------ helpers
  const now = () => { const d = new Date(); return { hour: d.getHours(), weekday: d.getDay() || 7, month: d.getMonth() + 1 }; };
  const daypart = h => h >= 5 && h < 12 ? "morning" : h < 17 && h >= 12 ? "afternoon" : h >= 17 && h < 22 ? "evening" : "night";
  const season = m => [12, 1, 2].includes(m) ? "winter" : [3, 4, 5].includes(m) ? "spring" : [6, 7, 8].includes(m) ? "summer" : "autumn";
  const stars = r => r ? "★".repeat(Math.floor(r)) + (r % 1 ? "½" : "") : "";
  const runtime = m => { if (!m) return ""; const h = Math.floor(m / 60), mm = Math.round(m % 60);
    return S.lang === "tr" ? (h ? `${h}s ${mm}dk` : `${mm} dk`) : (h ? `${h}h ${mm}m` : `${mm}m`); };
  const money = v => v ? "$" + (v >= 1e9 ? (v / 1e9).toFixed(2) + "B" : (v / 1e6).toFixed(0) + "M") : null;
  const initial = n => (n || "?").trim().charAt(0).toUpperCase();
  function reasonText(r) {
    const f = T().reasons[r.code];
    if (!f) return null;
    try { return f(r.value); } catch { return null; }
  }

  // ------------------------------------------------------------------ shell
  function renderShell() {
    document.documentElement.lang = S.lang;
    const routes = [["#/", "nav_discover", "✨"], ["#/series", "nav_series", "📺"], ["#/profile", "nav_profile", "👤"], ["#/search", "nav_search", "🔎"], ["#/about", "nav_about", "ℹ️"]];
    const cur = location.hash.split("?")[0] || "#/";
    $("#nav").innerHTML = routes.map(([h, k]) => `<a href="${h}" class="${cur === h ? "active" : ""}">${T()[k]}</a>`).join("");
    $("#tabbar").innerHTML = routes.map(([h, k, i]) => `<a href="${h}" class="${cur === h ? "active" : ""}"><span class="i">${i}</span>${T()[k]}</a>`).join("");
    if (navigator.userAgent.includes("CineMoodApp") && !$("#srvBtn")) {
      const b = document.createElement("button"); b.id = "srvBtn"; b.className = "pill-select"; b.textContent = "⚙";
      b.title = T().server; b.onclick = () => window.CineMoodApp && window.CineMoodApp.openSettings();
      $(".top-actions").prepend(b);
    }
    $("#langToggle").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.lang === S.lang));
    $("#region").innerHTML = REGIONS.map(r => `<option ${r === S.region ? "selected" : ""}>${r}</option>`).join("");
    $("#footer").innerHTML = `
      <div class="tmdb">${esc(T().attribution_tmdb)} <a href="https://www.themoviedb.org" target="_blank" rel="noopener"><u>TMDB</u></a></div>
      <div>${esc(T().attribution_weather)}</div>
      <div>${esc(T().attribution_jw)} · <a href="https://www.justwatch.com" target="_blank" rel="noopener"><u>JustWatch</u></a></div>
      <div>${esc(T().attribution_imdb)}</div>
      <div>${esc(T().attribution_lb)} ${esc(T().attribution_ml)}</div>
      <div style="margin-top:6px">CineMood · ${esc(T().personal)}</div>`;
  }

  // ------------------------------------------------------------------ discover
  function connectCard() {
    const t = T();
    if (S.profile) {
      const st = S.profile.stats;
      return `<div class="glass connect">
        <div class="connected">
          <div class="avatar">${esc(initial(S.profile.display_name))}</div>
          <div class="meta"><span>${t.connected_as} · Letterboxd</span><b>${esc(S.profile.display_name || S.profile.username)}</b>
            <span>${st.films} ${t.films_short} · ${st.watchlist} ${t.watchlist_short}${st.avg_rating ? ` · ★ ${st.avg_rating}` : ""}</span></div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            ${S.profile.username ? `<button class="btn btn-ghost" id="btnLbSync" title="${esc(t.refresh)}" style="padding:8px 11px">↻ ${t.refresh}</button>` : ""}
            <button class="btn btn-ghost" id="btnDisconnect">${t.disconnect}</button>
          </div>
        </div>
        ${!S.profile.sources.includes("export") ? `<div class="note" style="margin:0">ℹ ${t.rss_note}
          <div style="margin-top:8px"><a class="btn btn-ghost" style="padding:7px 12px" href="https://letterboxd.com/settings/data/" target="_blank" rel="noopener">${t.export_link}</a></div></div>` : ""}
        <label class="dropzone" id="drop">⬆ ${t.import_more}<small>${t.upload_hint}</small><input type="file" id="fileIn" accept=".zip,.csv" hidden></label>
        <div class="divider">👥 ${t.together}</div>
        ${S.partner ? `<div class="row-mini"><span class="chip accent">👥 ${esc(S.profile.display_name)} + ${esc(S.partner.display_name)}</span>
            <button class="btn btn-ghost" id="btnPartnerRm" style="padding:6px 12px">✕</button></div>`
          : `<form class="input-row" id="partnerForm"><input class="input" id="partnerUser" placeholder="${t.together_ph}" autocomplete="off" autocapitalize="off">
            <button class="btn btn-ghost" id="btnPartner">${t.connect_btn}</button></form>`}
        <p style="font-size:12px">${t.together_hint}</p>
      </div>`;
    }
    const users = (S.health?.ml_users || []).map(u => `<option value="${u}" ${S.mlUser == u ? "selected" : ""}>#${u}</option>`).join("");
    return `<div class="glass connect">
      <h3><span class="lb-dots"><i style="background:#ff8000"></i><i style="background:#00e054"></i><i style="background:#40bcf4"></i></span>${t.connect_title}</h3>
      <p>${t.connect_sub}</p>
      <form class="input-row" id="connectForm"><input class="input" id="lbUser" placeholder="${t.username_ph}" autocomplete="off" autocapitalize="off">
        <button class="btn btn-primary" id="btnConnect">${t.connect_btn}</button></form>
      <label class="dropzone" id="drop">⬆ ${t.upload_btn}<small>${t.upload_hint}</small><input type="file" id="fileIn" accept=".zip,.csv" hidden></label>
      <div class="divider">${t.or}</div>
      <div class="row-mini">${t.demo_user}: <select id="mlUser"><option value="">—</option>${users}</select></div>
    </div>`;
  }

  function tvConnectCard() {
    const t = T();
    if (S.tvProfile) {
      const st = S.tvProfile.stats;
      return `<div class="glass connect">
        <div class="connected">
          <div class="avatar">${esc(initial(S.tvProfile.display_name))}</div>
          <div class="meta"><span>${t.connected_as} · CineMood</span><b>${esc(S.tvProfile.display_name || "")}</b>
            <span>${st.shows} ${t.shows_short} · ${st.watchlist} ${t.watchlist_short}${st.avg_rating ? ` · ★ ${st.avg_rating}` : ""}</span></div>
          <button class="btn btn-ghost" id="btnTvDisconnect">${t.disconnect}</button>
        </div>
        <label class="dropzone" id="tvDrop">⬆ ${t.tv_csv}<small>${t.tv_csv_hint}</small><input type="file" id="tvFileIn" accept=".csv" hidden></label>
        <p>${t.tv_local}</p>
      </div>`;
    }
    return `<div class="glass connect">
      <h3><span class="lb-dots"><i style="background:#ff4d6d"></i><i style="background:#ffbe0b"></i></span>${t.tv_profile_title}</h3>
      <p>${t.tv_profile_sub}</p>
      <label class="dropzone" id="tvDrop">⬆ ${t.tv_csv}<small>${t.tv_csv_hint}</small><input type="file" id="tvFileIn" accept=".csv" hidden></label>
      <p>💡 ${t.tv_local}</p>
    </div>`;
  }

  function tmdbBanner() {
    const stale = S.health && S.health.version !== "2.3"
      ? `<div class="banner" style="background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.4);color:#fde68a">🔄 ${esc(T().stale_server)}</div>`
      : "";
    if (!S.health || S.health.tmdb) return stale;
    const t = T();
    if (!S.health.tmdb_configured && S.health.can_setup_tmdb) {
      return stale + `<form class="banner" id="tmdbSetupForm" style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;justify-content:space-between">
        <div style="flex:1;min-width:240px"><b>🔑 ${t.tmdb_setup_title}</b> — ${t.tmdb_setup_sub}
          <a href="https://www.themoviedb.org/settings/api" target="_blank" rel="noopener"><u>${t.tmdb_setup_link}</u></a></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap">
          <input class="input" id="tmdbKeyInput" type="password" placeholder="${t.tmdb_setup_ph}" autocomplete="off" style="min-width:220px;padding:7px 10px">
          <button class="btn btn-primary" id="tmdbKeyBtn" style="padding:7px 14px">${t.tmdb_setup_save}</button>
        </div></form>`;
    }
    return stale + `<div class="banner">⚠ ${t.offline}</div>`;
  }
  function bindTmdbSetup() {
    const form = $("#tmdbSetupForm"); if (!form) return;
    form.onsubmit = async e => {
      e.preventDefault();
      const input = $("#tmdbKeyInput"), btn = $("#tmdbKeyBtn");
      const api_key = (input.value || "").trim();
      if (!api_key) return;
      btn.disabled = true;
      try {
        await api("/api/setup/tmdb", { method: "POST", body: JSON.stringify({ api_key }) });
        S.health = await api("/api/health");
        S.results = null; S.tvResults = null; S.providerList = {};
        toast(T().tmdb_setup_ok);
        renderDiscover(S.mode);
      } catch (err) {
        toast(errMsg(err));
        btn.disabled = false;
      }
    };
  }

  function visibleMoodKeys() {
    const t = T();
    const all = Object.keys(t.moods);
    if (S.moodCat === "feel") return MOOD_CAT_KEYS.feel.filter(k => t.moods[k]);
    if (S.moodCat === "style") return MOOD_CAT_KEYS.style.filter(k => t.moods[k]);
    return all;
  }
  function moodCardsHTML() {
    const t = T();
    return visibleMoodKeys().map(m => `
        <button class="mood ${S.mood === m ? "on" : ""}" data-mood="${m}" style="--mc:${MOOD_COLOR[m] || "#a78bfa"}">
          <span class="emo">${MOOD_EMOJI[m]}</span><b>${t.moods[m][0]}</b><small>${t.moods[m][1]}</small></button>`).join("");
  }
  function syncMoodPromptState() {
    const hasP = !!(S.prompt || "").trim();
    const g = $("#moodGrid");
    if (g) g.classList.toggle("prompt-dim", hasP);
    const badge = $("#activeMoodChip");
    if (badge) {
      badge.innerHTML = hasP
        ? esc(T().ai_mood_overridden)
        : `${MOOD_EMOJI[S.mood] || ""} ${esc(T().moods[S.mood]?.[0] || "")}`;
    }
  }
  function bindMoodCards() {
    document.querySelectorAll(".mood").forEach(b => b.onclick = () => {
      if (S.prompt) {
        S.prompt = "";
        const pb = $("#aiPromptBox");
        if (pb) { pb.outerHTML = aiPromptBox(S.mode === "tv"); bindAiPrompt(S.mode === "tv"); }
      }
      S.mood = b.dataset.mood; store.set("mood", S.mood);
      document.querySelectorAll(".mood").forEach(x => x.classList.toggle("on", x === b));
      syncMoodPromptState();
      $("#strategyBox").style.display = LIFT_MOODS.includes(S.mood) ? "" : "none";
      if (!LIFT_MOODS.includes(S.mood)) {
        S.strategy = "match";
        document.querySelectorAll('[data-seg="strategy"] button').forEach(x => x.classList.toggle("on", x.dataset.v === "match"));
      }
      recommend();
    });
  }

  function aiPromptBox(tv) {
    const t = T();
    const llm = S.health?.llm || {};
    const canSetup = S.health?.can_setup_llm !== false;
    const provLabel = llm.label || t.ai_source_labels?.[llm.provider] || llm.provider || "";
    const statusText = llm.configured
      ? `${(llm.provider === "ollama" || llm.label === "LM Studio") ? "🖥️" : "🤖"} ${provLabel}${llm.model ? " · " + llm.model : ""}`
      : `⚡ ${t.ai_status_fallback}`;
    const examples = tv ? t.ai_examples_tv : t.ai_examples;
    const curProv = S.llmProviderDraft || llm.provider || "gemini";
    const needsKey = curProv !== "ollama";
    const showUrl = curProv === "ollama" || curProv === "openai";
    const defaultModelPh = curProv === "gemini" ? "gemini-flash-lite-latest" : curProv === "ollama" ? "llama3.2" : curProv === "groq" ? "llama-3.3-70b-versatile" : "gpt-4o-mini";
    const defaultUrlPh = curProv === "ollama" ? (llm.url || "http://127.0.0.1:11434") : "https://api.openai.com/v1 (veya http://127.0.0.1:1234/v1)";
    const localBlock = Array.isArray(S.localModels)
      ? (S.localModels.length
          ? `<div class="llm-local-list"><span>${esc(t.ai_local_found(S.localModels.length))}</span>${S.localModels.map((m, idx) =>
              `<button type="button" class="ai-chip" data-pick-local="${idx}">🖥️ ${esc(m.provider)} · ${esc(m.model)}</button>`).join("")}</div>`
          : `<div class="llm-local-list"><span>ℹ ${esc(t.ai_no_local)}</span></div>`)
      : "";
    const setupHtml = S.llmSetupOpen && canSetup ? `
      <form class="llm-setup" id="llmSetupForm">
        <p><b>🔑 ${esc(t.ai_setup_title)}</b> — ${esc(t.ai_setup_sub)}
          ${curProv === "gemini" ? ` <a href="https://aistudio.google.com/apikey" target="_blank" rel="noopener"><u>${esc(t.ai_gemini_link)}</u></a>` : ""}
          ${curProv === "groq" ? ` <a href="https://console.groq.com/keys" target="_blank" rel="noopener"><u>${esc(t.ai_groq_link)}</u></a>` : ""}</p>
        <div class="llm-grid">
          <select class="pill-select" id="llmProvSel">${Object.entries(t.ai_providers).map(([k, lbl]) =>
            `<option value="${k}" ${curProv === k ? "selected" : ""}>${esc(lbl)}</option>`).join("")}</select>
          ${needsKey ? `<input class="input" id="llmKeyIn" type="password" placeholder="${esc(t.ai_key_ph)}${curProv === "openai" ? " (LM Studio: boş)" : ""}" autocomplete="off">` : ""}
          <input class="input" id="llmModelIn" type="text" placeholder="${esc(t.ai_model_ph)}: ${esc(defaultModelPh)}" value="${esc(curProv === llm.provider && llm.model ? llm.model : "")}" autocomplete="off">
          ${showUrl ? `<input class="input" id="llmUrlIn" type="text" placeholder="${esc(defaultUrlPh)}" value="${esc(curProv === "ollama" ? (llm.url || "http://127.0.0.1:11434") : "")}" autocomplete="off">` : ""}
        </div>
        ${localBlock}
        <div class="llm-actions">
          <button type="submit" class="btn btn-primary" id="llmSaveBtn" style="padding:8px 14px">${esc(t.ai_save)}</button>
          <button type="button" class="btn btn-ghost" id="llmDetectBtn" style="padding:8px 12px">🔍 ${esc(t.ai_detect_local)}</button>
          ${llm.configured ? `<button type="button" class="btn btn-ghost" id="llmDisableBtn" style="padding:8px 12px">${esc(t.ai_disable)}</button>` : ""}
        </div>
      </form>` : "";
    return `<section class="ai-prompt-box" id="aiPromptBox">
      <div class="ai-head">
        <h3>✨ ${esc(t.ai_title)}</h3>
        <span style="flex:1"></span>
        ${canSetup ? `<button type="button" class="ai-status-btn ${llm.configured ? "active" : ""}" id="btnToggleLlmSetup">${esc(statusText)} ⚙</button>`
          : `<span class="ai-status-btn ${llm.configured ? "active" : ""}">${esc(statusText)}</span>`}
      </div>
      <form class="ai-row" id="aiPromptForm">
        <div class="ai-input-wrap">
          <input class="input" id="aiPromptIn" type="text" maxlength="300" value="${esc(S.prompt || "")}" placeholder="${esc(tv ? t.ai_ph_tv : t.ai_ph)}" autocomplete="off">
          ${S.prompt ? `<button type="button" class="ai-clear-x" id="aiPromptClear" title="${esc(t.ai_clear)}">✕</button>` : ""}
        </div>
        <button type="submit" class="btn btn-primary" style="padding:11px 16px">✨ ${esc(t.ai_btn)}</button>
      </form>
      <div class="ai-chips">${examples.map(ex =>
        `<button type="button" class="ai-chip" data-ai-ex="${esc(ex.q)}">${ex.icon} ${esc(ex.label)}</button>`).join("")}</div>
      ${setupHtml}
    </section>`;
  }

  function bindAiPrompt(tv) {
    const box = $("#aiPromptBox"); if (!box) return;
    const redraw = () => {
      const el = $("#aiPromptBox");
      if (el) { el.outerHTML = aiPromptBox(tv); bindAiPrompt(tv); }
    };
    const form = $("#aiPromptForm"), inp = $("#aiPromptIn");
    if (form && inp) {
      form.onsubmit = e => {
        e.preventDefault();
        S.prompt = inp.value.trim();
        redraw();
        syncMoodPromptState();
        recommend(true);
      };
    }
    const clr = $("#aiPromptClear");
    if (clr) clr.onclick = () => { S.prompt = ""; redraw(); syncMoodPromptState(); recommend(); };
    box.querySelectorAll("[data-ai-ex]").forEach(b => b.onclick = () => {
      S.prompt = b.dataset.aiEx;
      redraw();
      syncMoodPromptState();
      recommend(true);
    });
    const tog = $("#btnToggleLlmSetup");
    if (tog) tog.onclick = () => {
      S.llmSetupOpen = !S.llmSetupOpen;
      if (S.llmSetupOpen && !S.llmProviderDraft) S.llmProviderDraft = S.health?.llm?.provider || "gemini";
      redraw();
    };
    const provSel = $("#llmProvSel");
    if (provSel) provSel.onchange = () => { S.llmProviderDraft = provSel.value; redraw(); };
    const detectBtn = $("#llmDetectBtn");
    if (detectBtn) detectBtn.onclick = async () => {
      detectBtn.disabled = true; detectBtn.textContent = "⏳ " + T().ai_detecting;
      try { S.localModels = await api("/api/llm/local-models"); } catch { S.localModels = []; }
      redraw();
    };
    box.querySelectorAll("[data-pick-local]").forEach(b => b.onclick = () => {
      const m = (S.localModels || [])[+b.dataset.pickLocal]; if (!m) return;
      S.llmProviderDraft = m.provider;
      redraw();
      const mi = $("#llmModelIn"), ui = $("#llmUrlIn");
      if (mi) mi.value = m.model || "";
      if (ui && m.url) ui.value = m.url;
    });
    const setupForm = $("#llmSetupForm");
    if (setupForm) setupForm.onsubmit = async e => {
      e.preventDefault();
      const btn = $("#llmSaveBtn"); if (btn) btn.disabled = true;
      const provider = $("#llmProvSel")?.value || "gemini";
      const api_key = ($("#llmKeyIn")?.value || "").trim();
      const model = ($("#llmModelIn")?.value || "").trim();
      const base_url = ($("#llmUrlIn")?.value || "").trim();
      try {
        await api("/api/setup/llm", { method: "POST", body: JSON.stringify({ provider, api_key, model, base_url }) });
        S.health = await api("/api/health");
        S.llmSetupOpen = false;
        S.llmProviderDraft = S.health?.llm?.provider || provider;
        toast("✓ " + T().ai_saved);
        redraw();
        if (S.prompt) recommend();
      } catch (err) {
        toast(errMsg(err));
        if (btn) btn.disabled = false;
      }
    };
    const disBtn = $("#llmDisableBtn");
    if (disBtn) disBtn.onclick = async () => {
      disBtn.disabled = true;
      try {
        await api("/api/setup/llm", { method: "POST", body: JSON.stringify({ provider: "none" }) });
        S.health = await api("/api/health");
        S.llmSetupOpen = false; S.llmProviderDraft = "gemini";
        toast(T().ai_disabled);
        redraw();
      } catch (err) { toast(errMsg(err)); disBtn.disabled = false; }
    };
  }

  function renderDiscover(mode = "movie") {
    S.mode = mode; const tv = mode === "tv";
    const t = T(); const n = now(); const dp = daypart(n.hour);
    const greet = t["greet_" + dp];
    const who = (mode === "tv" ? S.tvProfile : S.profile) || S.profile;
    const name = who ? `, ${esc((who.display_name || "").split(" ")[0])}` : "";
    const seg = (key, opts, icons) => `<div class="seg" data-seg="${key}">${Object.entries(opts).map(([k, v]) =>
      `<button data-v="${k}" class="${S[key] === k ? "on" : ""}">${icons ? icons[k] + " " : ""}${v}</button>`).join("")}</div>`;
    $("#app").innerHTML = `
      ${tmdbBanner()}
      <section class="hero">
        <div>
          <div class="ctx-chips">
            <span class="chip">🗓 ${t.days[n.weekday]} ${t.dayparts[dp]}</span>
            <span class="chip">🍂 ${t.seasons[season(n.month)]}</span>
            ${weatherChip()}
            <span class="chip">📍 ${S.region}</span>
          </div>
          <h1>${greet}${name}.<br><span class="grad">${tv ? t.series_hero : (S.lang === "tr" ? "Bu gece ne izliyoruz?" : "What are we watching?")}</span></h1>
          <p>${tv ? t.series_sub : t.hero_sub}</p>
        </div>
        ${tv ? tvConnectCard() : connectCard()}
      </section>

      ${aiPromptBox(tv)}

      <h2 class="section-title"><span class="num">1</span>${t.mood_title}
        <span class="chip accent small" id="activeMoodChip">${MOOD_EMOJI[S.mood] || ""} ${esc(t.moods[S.mood]?.[0] || "")}</span>
        <span style="flex:1"></span>
        <div class="mood-tabs" id="moodTabs">${Object.entries(t.mood_cats).map(([k, lbl]) =>
          `<button type="button" data-mcat="${k}" class="${S.moodCat === k ? "on" : ""}">${lbl}</button>`).join("")}</div>
      </h2>
      <div class="mood-grid" id="moodGrid">${moodCardsHTML()}</div>
      <div id="strategyBox" style="margin-bottom:18px;${LIFT_MOODS.includes(S.mood) ? "" : "display:none"}">
        ${seg("strategy", { match: "🎭 " + t.strategy_match, lift: "🌈 " + t.strategy_lift })}
      </div>

      <h2 class="section-title"><span class="num">2</span>${S.lang === "tr" ? "Ortam" : "Setting"}</h2>
      <div class="controls">
        <div class="control"><label>${t.device}</label>${seg("device", t.devices, DEVICE_ICON)}</div>
        <div class="control"><label>${t.companion}</label>${seg("companion", t.companions, COMP_ICON)}</div>
        <div class="control"><label>${t.discovery}</label>${seg("discovery", t.disc)}</div>
      </div>
      ${filterPanel(tv)}
      <div class="cta-row">
        <button class="btn btn-primary btn-xl" id="btnRecommend">✨ ${tv ? t.recommend_tv : t.recommend_btn}</button>
        <button class="btn btn-ghost btn-xl" id="btnLucky">🎲 ${t.lucky}</button>
      </div>
      <section id="results"></section>`;
    bindTmdbSetup();
    bindAiPrompt(tv);
    bindDiscover();
    syncMoodPromptState();
    const cached = tv ? S.tvResults : S.results;
    if (cached) renderResults(cached); else autoRecommend();
  }

  function activeFilterCount() {
    const f = S.filters;
    return (f.runtime_mode !== "any" ? 1 : 0) + f.genres.length + f.exclude_genres.length + f.countries.length +
      (f.year_from ? 1 : 0) + (f.year_to ? 1 : 0) + (f.min_rating ? 1 : 0) + (f.providers.length ? 1 : 0) + (f.only_watchlist ? 1 : 0) +
      (f.actors?.length || 0) + (f.directors?.length || 0);
  }
  function personTagHTML(p, role, compact = false) {
    const isDir = role === "director";
    const av = p.photo ? `<img src="${esc(p.photo)}" alt="" loading="lazy">` : `<span class="pt-ph">${isDir ? "🎬" : "🎭"}</span>`;
    return `<span class="ptag ${isDir ? "dir" : ""}" ${compact ? 'style="padding:2px 7px 2px 3px;font-size:12px"' : ""}>${av}<span>${isDir ? "🎬 " : "🎭 "}${esc(p.name)}</span>
      <button type="button" data-rm-person="${p.id}" data-rm-role="${role}" aria-label="Remove">✕</button></span>`;
  }
  function filterPanel(tv) {
    const t = T(), f = S.filters, n = activeFilterCount();
    const actors = f.actors || [], directors = f.directors || [];
    const totalPeople = actors.length + directors.length;
    const lengths = tv ? t.lengths_tv : t.lengths;
    if (tv && !lengths[f.runtime_mode]) f.runtime_mode = "any";
    const years = []; for (let y = new Date().getFullYear(); y >= 1920; y -= (y > 2000 ? 1 : 5)) years.push(y);
    const yearSel = (key, label) => `<select class="pill-select" data-fyear="${key}"><option value="">${label}</option>${years.map(y =>
      `<option ${f[key] == y ? "selected" : ""}>${y}</option>`).join("")}</select>`;
    const summaryPeople = totalPeople
      ? [...directors.map(p => personTagHTML(p, "director", true)), ...actors.map(p => personTagHTML(p, "actor", true))].join("")
      : `<span class="chip small p-quick" data-open-people>🎭🎬 ${t.f_people_hint}</span>`;
    return `<details class="filters glass" ${S.filtersOpen ? "open" : ""} id="filterBox">
      <summary><span>🎛 ${t.filters}</span>${n ? `<span class="chip accent small">${n} ${t.active_filters}</span>` : ""}${summaryPeople}
        <span id="filterLiveStatus"></span>
        <span style="flex:1"></span>${n ? `<button type="button" class="btn btn-ghost" id="fClear" style="padding:6px 12px">${t.clear}</button>` : ""}</summary>
      <div class="person-grid">
        <div class="person-picker" data-picker="actor">
          <label>🎭 ${t.f_actors}</label>
          <div class="person-input-wrap">
            <span class="p-ico">⌕</span>
            <input class="input" id="actorSearchIn" type="text" placeholder="${esc(t.f_actors_ph)}" autocomplete="off">
            <div class="person-dd" id="actorDd"></div>
          </div>
          <div class="person-tags">${actors.map(p => personTagHTML(p, "actor")).join("")}</div>
        </div>
        <div class="person-picker" data-picker="director">
          <label>🎬 ${tv ? t.f_directors_tv : t.f_directors}</label>
          <div class="person-input-wrap">
            <span class="p-ico">⌕</span>
            <input class="input" id="directorSearchIn" type="text" placeholder="${esc(tv ? t.f_directors_tv_ph : t.f_directors_ph)}" autocomplete="off">
            <div class="person-dd" id="directorDd"></div>
          </div>
          <div class="person-tags">${directors.map(p => personTagHTML(p, "director")).join("")}</div>
        </div>
      </div>
      ${totalPeople >= 1 ? `<div class="person-opts-bar">
        <span>${t.person_scope_label}</span>
        <div class="seg" data-fseg="person_scope">
          <button type="button" data-v="recommend" class="${(f.person_scope || "recommend") === "recommend" ? "on" : ""}">${t.person_scope_rec}</button>
          <button type="button" data-v="all" class="${f.person_scope === "all" ? "on" : ""}">${tv ? t.person_scope_all_tv : t.person_scope_all}</button>
        </div>
        ${f.person_scope === "all" ? `<span>${t.person_sort_label}</span>
          <div class="seg" data-fseg="person_sort">${Object.entries(t.person_sorts).map(([sk, sl]) =>
            `<button type="button" data-v="${sk}" class="${(f.person_sort || "score") === sk ? "on" : ""}">${sl}</button>`).join("")}</div>` : ""}
        ${totalPeople >= 2 ? `<span>${t.people_mode_label}</span>
          <div class="seg" data-fseg="people_mode">
            <button type="button" data-v="any" class="${(f.people_mode || "any") === "any" ? "on" : ""}">${t.people_any}</button>
            <button type="button" data-v="all" class="${f.people_mode === "all" ? "on" : ""}">🤝 ${t.people_all}</button>
          </div>` : ""}
      </div>` : ""}
      <div class="f-grid">
        <div class="f-block"><label>${t.max_runtime}</label><div class="seg" data-fseg="runtime_mode">${Object.entries(lengths).map(([k, v]) =>
          `<button data-v="${k}" class="${f.runtime_mode === k ? "on" : ""}" title="${k === "short" ? (S.lang === "tr" ? "40 dakikadan kısa" : "under 40 minutes") : ""}">${v}</button>`).join("")}</div></div>
        <div class="f-block"><label>${t.f_years}</label><div class="row-mini">${yearSel("year_from", t.from)} – ${yearSel("year_to", t.to)}</div></div>
        <div class="f-block"><label>${t.f_rating}</label><div class="seg" data-fseg="min_rating">${[[null, t.any], [6, "6+"], [7, "7+"], [7.5, "7.5+"], [8, "8+"]].map(([v, l]) =>
          `<button data-v="${v}" class="${String(f.min_rating) === String(v) ? "on" : ""}">${l}</button>`).join("")}</div></div>
      </div>
      <div class="f-block"><label>${t.f_genres} <small>${t.f_genres_hint}</small></label><div class="chips">${ALL_GENRES.map(g => {
        const st = f.genres.includes(g) ? "inc" : f.exclude_genres.includes(g) ? "exc" : "";
        return `<button class="fchip ${st}" data-genre="${g}">${st === "inc" ? "✓ " : st === "exc" ? "⊘ " : ""}${esc(gName(g))}</button>`; }).join("")}</div></div>
      <div class="f-block"><label class="toggle" style="text-transform:none;letter-spacing:0;font-size:14px;color:var(--text)">
        <input type="checkbox" id="fOnlyWl" ${f.only_watchlist ? "checked" : ""}><span></span>🔖 ${t.only_wl}</label></div>
      <div class="f-block"><label>📺 ${t.f_providers} <small>${t.f_providers_hint} · ${S.region}</small></label><div class="chips" id="provChips">${providerChips()}</div></div>
      <div class="f-block"><label>${t.f_countries}</label><div class="chips">${COUNTRIES.map(c =>
        `<button class="fchip ${f.countries.includes(c) ? "inc" : ""}" data-country="${c}">${f.countries.includes(c) ? "✓ " : ""}${esc(t.countries[c] || c)}</button>`).join("")}</div></div>
    </details>`;
  }
  function providerChips() {
    const list = S.providerList[S.region];
    if (!list) { loadProviders(); return `<span class="chip small">…</span>`; }
    if (!list.length) return `<span style="color:var(--dim);font-size:13px">—</span>`;
    return list.map(p => { const ids = p.ids || [p.id]; const on = ids.some(i => S.filters.providers.includes(i));
      return `<button class="fchip prov-chip ${on ? "inc" : ""}" data-prov="${ids.join(",")}">
      ${p.logo ? `<img src="${p.logo}" alt="">` : ""}${esc(p.name)}</button>`; }).join("");
  }
  async function loadProviders() {
    if (S._provLoading) return; S._provLoading = true;
    try { S.providerList[S.region] = await api(`/api/providers?region=${S.region}`); } catch { S.providerList[S.region] = []; }
    S._provLoading = false;
    const box = $("#provChips"); if (box) { box.innerHTML = providerChips(); bindProviderChips(); }
  }
  function bindProviderChips() {
    document.querySelectorAll("[data-prov]").forEach(b => b.onclick = () => {
      const ids = b.dataset.prov.split(",").map(Number), f = S.filters;   // one chip = all variants of a service
      const on = ids.some(i => f.providers.includes(i));
      f.providers = on ? f.providers.filter(x => !ids.includes(x)) : [...new Set([...f.providers, ...ids])]; saveFilters();
    });
  }
  function saveFilters(rerender = true, keepOpen = false) {
    store.set("filters", S.filters); S.results = null; S.tvResults = null;
    if (rerender) {
      const box = $("#filterBox");
      if (box) {
        S.filtersOpen = keepOpen ? box.open : true;
        box.outerHTML = filterPanel(S.mode === "tv");
        bindFilters();
      }
    }
    recommend();
  }
  function addPersonFilter(role, person, openDrawer = true) {
    const key = role === "director" ? "directors" : "actors";
    const list = S.filters[key] || (S.filters[key] = []);
    if (!list.some(x => x.id === person.id)) {
      list.push({ id: +person.id, name: person.name, photo: person.photo || null });
    }
    store.set("filters", S.filters); S.results = null; S.tvResults = null;
    if (openDrawer) S.filtersOpen = true;
    const box = $("#filterBox");
    if (box) { box.outerHTML = filterPanel(S.mode === "tv"); bindFilters(); }
    recommend();
  }
  function removePersonFilter(role, id) {
    const key = role === "director" ? "directors" : "actors";
    S.filters[key] = (S.filters[key] || []).filter(x => x.id !== +id);
    store.set("filters", S.filters); S.results = null; S.tvResults = null;
    const box = $("#filterBox");
    if (box) { S.filtersOpen = box.open; box.outerHTML = filterPanel(S.mode === "tv"); bindFilters(); }
    recommend();
  }
  function bindPersonAutocomplete(inputEl, ddEl, role) {
    if (!inputEl || !ddEl) return;
    let timer = null, seq = 0, items = [], activeIdx = -1;
    const close = () => { ddEl.classList.remove("open"); ddEl.innerHTML = ""; items = []; activeIdx = -1; };
    const deptLabel = d => d === "Directing" ? T().dept_directing : d === "Acting" ? T().dept_acting : (d || "");
    const choose = idx => {
      const p = items[idx]; if (!p) return;
      close(); inputEl.value = "";
      addPersonFilter(role, p, true);
    };
    const renderDd = list => {
      items = list; activeIdx = list.length ? 0 : -1;
      const chosenIds = new Set((S.filters[role === "director" ? "directors" : "actors"] || []).map(x => x.id));
      if (!list.length) { ddEl.innerHTML = `<div class="person-dd-msg">${esc(T().person_none)}</div>`; ddEl.classList.add("open"); return; }
      ddEl.innerHTML = list.map((p, i) => `
        <button type="button" class="person-opt ${i === 0 ? "active" : ""}" data-pidx="${i}">
          ${p.photo ? `<img class="p-ava" src="${esc(p.photo)}" alt="" loading="lazy">` : `<span class="p-ava">${esc(initial(p.name))}</span>`}
          <span class="p-info"><b>${chosenIds.has(p.id) ? "✓ " : ""}${esc(p.name)}</b>
            ${(p.known_for || []).length ? `<small>${esc(p.known_for.join(" · "))}</small>` : ""}</span>
          ${deptLabel(p.department) ? `<span class="p-dept">${esc(deptLabel(p.department))}</span>` : ""}
        </button>`).join("");
      ddEl.classList.add("open");
      ddEl.querySelectorAll("[data-pidx]").forEach(btn => {
        btn.onmousedown = e => { e.preventDefault(); choose(+btn.dataset.pidx); };
      });
    };
    inputEl.oninput = () => {
      clearTimeout(timer);
      const q = inputEl.value.trim();
      if (q.length < 2) { close(); return; }
      if (S.health && !S.health.tmdb) {
        ddEl.innerHTML = `<div class="person-dd-msg">⚠ ${esc(T().person_offline)}</div>`;
        ddEl.classList.add("open");
        return;
      }
      const mySeq = ++seq;
      ddEl.innerHTML = `<div class="person-dd-msg">${esc(T().person_searching)}</div>`;
      ddEl.classList.add("open");
      timer = setTimeout(async () => {
        try {
          const res = await api(`/api/person/search?${new URLSearchParams({ q, role, lang: S.lang })}`);
          if (mySeq !== seq) return;
          renderDd(res || []);
        } catch { if (mySeq === seq) close(); }
      }, 220);
    };
    inputEl.onkeydown = e => {
      if (!ddEl.classList.contains("open") || !items.length) {
        if (e.key === "Escape") close();
        return;
      }
      if (e.key === "ArrowDown") { e.preventDefault(); activeIdx = (activeIdx + 1) % items.length; }
      else if (e.key === "ArrowUp") { e.preventDefault(); activeIdx = (activeIdx - 1 + items.length) % items.length; }
      else if (e.key === "Enter") { e.preventDefault(); choose(activeIdx >= 0 ? activeIdx : 0); return; }
      else if (e.key === "Escape") { e.preventDefault(); close(); return; }
      else return;
      ddEl.querySelectorAll(".person-opt").forEach((el, i) => el.classList.toggle("active", i === activeIdx));
      ddEl.querySelector(".person-opt.active")?.scrollIntoView({ block: "nearest" });
    };
    inputEl.onblur = () => setTimeout(close, 160);
  }
  function bindFilters() {
    const box = $("#filterBox"); if (!box) return;
    box.addEventListener("toggle", () => { S.filtersOpen = box.open; });
    const qp = box.querySelector("[data-open-people]");
    if (qp) qp.onclick = e => {
      e.preventDefault(); e.stopPropagation();
      box.open = true; S.filtersOpen = true;
      setTimeout(() => $("#actorSearchIn")?.focus(), 30);
    };
    bindPersonAutocomplete($("#actorSearchIn"), $("#actorDd"), "actor");
    bindPersonAutocomplete($("#directorSearchIn"), $("#directorDd"), "director");
    box.querySelectorAll("[data-fseg]").forEach(seg => seg.querySelectorAll("button").forEach(b => b.onclick = () => {
      let v = b.dataset.v; if (seg.dataset.fseg === "min_rating") v = v === "null" ? null : +v;
      S.filters[seg.dataset.fseg] = v; saveFilters();
    }));
    box.querySelectorAll("[data-fyear]").forEach(sel => sel.onchange = () => {
      S.filters[sel.dataset.fyear] = sel.value ? +sel.value : null;
      if (S.filters.year_from && S.filters.year_to && S.filters.year_from > S.filters.year_to) {
        [S.filters.year_from, S.filters.year_to] = [S.filters.year_to, S.filters.year_from];
      }
      saveFilters();
    });
    box.querySelectorAll("[data-genre]").forEach(b => b.onclick = () => {
      const g = b.dataset.genre, f = S.filters;
      if (f.genres.includes(g)) { f.genres = f.genres.filter(x => x !== g); f.exclude_genres.push(g); }
      else if (f.exclude_genres.includes(g)) f.exclude_genres = f.exclude_genres.filter(x => x !== g);
      else f.genres.push(g);
      saveFilters();
    });
    box.querySelectorAll("[data-country]").forEach(b => b.onclick = () => {
      const c = b.dataset.country, f = S.filters;
      f.countries = f.countries.includes(c) ? f.countries.filter(x => x !== c) : [...f.countries, c]; saveFilters();
    });
    bindProviderChips();
    const ow = $("#fOnlyWl"); if (ow) ow.onchange = () => { S.filters.only_watchlist = ow.checked; saveFilters(); };
    const cl = $("#fClear"); if (cl) cl.onclick = e => { e.preventDefault(); e.stopPropagation(); S.filters = { runtime_mode: "any", genres: [], exclude_genres: [], countries: [], year_from: null, year_to: null, min_rating: null, providers: [], only_watchlist: false, actors: [], directors: [], people_mode: "any", person_scope: "recommend", person_sort: "score" }; saveFilters(); };
  }

  function bindDiscover() {
    bindFilters();
    bindWeatherChip();
    bindMoodCards();
    document.querySelectorAll("[data-mcat]").forEach(b => b.onclick = () => {
      S.moodCat = b.dataset.mcat;
      document.querySelectorAll("[data-mcat]").forEach(x => x.classList.toggle("on", x === b));
      const g = $("#moodGrid");
      if (g) { g.innerHTML = moodCardsHTML(); bindMoodCards(); }
    });
    document.querySelectorAll("[data-seg]").forEach(seg => seg.querySelectorAll("button").forEach(b => b.onclick = () => {
      const key = seg.dataset.seg; let v = b.dataset.v;
      if (key === "maxRuntime") v = v === "null" ? null : +v;
      S[key] = v; if (key !== "strategy") store.set(key, v);
      seg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
      recommend();
    }));
    $("#btnRecommend").onclick = () => {
      const hasPeopleAll = ((S.filters.actors?.length || 0) + (S.filters.directors?.length || 0)) > 0 && S.filters.person_scope === "all";
      if (S._filterFresh || hasPeopleAll) {
        S._filterFresh = false;
        const cur = S.mode === "tv" ? S.tvResults : S.results;
        if (cur && cur.items?.length) {
          $("#results")?.scrollIntoView({ behavior: "smooth", block: "start" });
          return;
        }
        return doRecommend(true);
      }
      const cur = (S.mode === "tv" ? S.tvResults : S.results)?.items || [];
      if (cur.length) {
        S._shown = [...new Set([...(S._shown || []), ...cur.map(i => i.tmdb_id)])].slice(-300);
        S._round = (S._round || 0) + 1;
      }
      S.seed = Math.floor(Math.random() * 2e9) + 1;
      doRecommend(true, S._shown && S._shown.length ? S._shown : null);
    };
    $("#btnLucky").onclick = () => {
      const res = S.mode === "tv" ? S.tvResults : S.results; const items = res?.items || [];
      if (!items.length) return recommend(true);
      // weighted random: better matches are more likely
      const w = items.map(i => Math.pow(i.match || 70, 3)); let r = Math.random() * w.reduce((a, b) => a + b, 0);
      const pick = items[w.findIndex(x => (r -= x) < 0)] || items[0];
      toast(T().lucky_toast); openMovie(pick.tmdb_id, false, pick.media || "movie");
    };
    const form = $("#connectForm");
    if (form) form.onsubmit = async e => {
      e.preventDefault();
      const u = $("#lbUser").value.trim(); if (!u) return;
      const b = $("#btnConnect"); b.disabled = true; b.innerHTML = `<span class="spinner"></span> ${T().connecting}`;
      try { setProfile(await api("/api/letterboxd/connect", { method: "POST", body: JSON.stringify({ username: u }) })); toast("✓ Letterboxd"); }
      catch (err) { toast(errMsg(err)); b.disabled = false; b.textContent = T().connect_btn; }
    };
    const ml = $("#mlUser");
    if (ml) ml.onchange = () => { S.mlUser = ml.value ? +ml.value : null; store.set("mlUser", S.mlUser); recommend(); };
    const pf = $("#partnerForm");
    if (pf) pf.onsubmit = async e => {
      e.preventDefault(); const u = $("#partnerUser").value.trim(); if (!u) return;
      const b = $("#btnPartner"); b.disabled = true; b.innerHTML = `<span class="spinner"></span>`;
      try { S.partner = await api("/api/letterboxd/partner", { method: "POST", body: JSON.stringify({ username: u }) });
        store.set("partner", S.partner); S.results = null; renderDiscover("movie"); toast("👥 " + S.partner.display_name); }
      catch (err) { toast(errMsg(err)); b.disabled = false; b.textContent = T().connect_btn; }
    };
    const prm = $("#btnPartnerRm");
    if (prm) prm.onclick = () => { S.partner = null; store.set("partner", null); S.results = null; renderDiscover("movie"); };
    const tvIn = $("#tvFileIn");
    if (tvIn) tvIn.onchange = async () => {
      const file = tvIn.files[0]; if (!file) return;
      const fd = new FormData(); fd.append("file", file); if (S.tvProfileId) fd.append("profile_id", S.tvProfileId);
      toast("⏳ " + file.name);
      try { setTvProfile(await api("/api/tv/import", { method: "POST", body: fd })); toast("✓ " + file.name); } catch (err) { toast(errMsg(err)); }
    };
    const tdc = $("#btnTvDisconnect");
    if (tdc) tdc.onclick = () => { S.tvProfile = null; S.tvProfileId = null; store.set("tvProfile", null); S.tvResults = null; renderDiscover("tv"); };
    const dc = $("#btnDisconnect");
    if (dc) dc.onclick = () => { S.profile = null; S.profileId = null; store.set("profile", null); S.results = null; renderDiscover(); };
    const lbSync = $("#btnLbSync");
    if (lbSync) lbSync.onclick = () => syncLetterboxd(true);
    bindUpload();
  }

  async function syncLetterboxd(manual = false) {
    if (!S.profileId || !S.profile?.username || S._lbSyncing) return;
    S._lbSyncing = true;
    const btn = $("#btnLbSync");
    if (btn) { btn.disabled = true; btn.innerHTML = `<span class="spinner"></span>`; }
    const prevFilms = S.profile.stats?.films || 0;
    const prevRated = S.profile.stats?.rated || 0;
    try {
      const updated = await api(`/api/profile/${S.profileId}/refresh`, { method: "POST" });
      S.profile = updated;
      const diff = (updated.stats?.films || 0) - prevFilms;
      const ratedChanged = (updated.stats?.rated || 0) !== prevRated;
      if (diff > 0 || ratedChanged) {
        S.results = null;
        toast(diff > 0 ? "✓ " + T().lb_synced_new(diff) : "✓ " + T().lb_synced);
        if ((location.hash.split("?")[0] || "#/") === "#/") renderDiscover("movie");
        else if (location.hash.startsWith("#/profile")) renderProfile();
      } else if (manual) {
        toast(T().lb_synced);
      }
    } catch (err) {
      if (manual) toast(errMsg(err));
    } finally {
      S._lbSyncing = false;
      const b2 = $("#btnLbSync");
      if (b2) { b2.disabled = false; b2.textContent = "↻ " + T().refresh; }
    }
  }

  function bindUpload() {
    const drop = $("#drop"), input = $("#fileIn");
    if (!drop) return;
    input.onchange = () => input.files[0] && upload(input.files[0]);
    ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("drag"); }));
    ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("drag"); }));
    drop.addEventListener("drop", e => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));
  }

  async function upload(file) {
    const fd = new FormData(); fd.append("file", file);
    if (S.profileId) fd.append("profile_id", S.profileId);
    toast("⏳ " + file.name);
    try { setProfile(await api("/api/letterboxd/import", { method: "POST", body: fd })); toast("✓ " + file.name); }
    catch (e) { toast(errMsg(e)); }
  }

  function setTvProfile(p) {
    S.tvProfile = p; S.tvProfileId = p.id; store.set("tvProfile", p.id); S.tvResults = null;
    if (S.mode === "tv" && location.hash.startsWith("#/series")) renderDiscover("tv");
  }
  function setProfile(p) {
    S.profile = p; S.profileId = p.id; store.set("profile", p.id); S.results = null;
    if (p.tv_profile_id && !S.tvProfileId) { S.tvProfileId = p.tv_profile_id; store.set("tvProfile", p.tv_profile_id); S.tvProfile = null; S.tvResults = null; }
    route();
  }

  let recTimer, recSeq = 0;
  function setFilterLiveStatus(html, clickable = false) {
    const el = $("#filterLiveStatus");
    if (!el) return;
    if (!html) { el.innerHTML = ""; return; }
    el.innerHTML = `<span class="chip small ${clickable ? "live-pill" : ""}">${html}</span>`;
    if (clickable) el.onclick = e => { e.preventDefault(); e.stopPropagation(); S._filterFresh = false; $("#results")?.scrollIntoView({ behavior: "smooth", block: "start" }); };
    else el.onclick = null;
  }
  function autoRecommend() { recommend(false, true); }
  function recommend(scroll, initial = false) {
    clearTimeout(recTimer);
    S._shown = []; S.seed = null; S._round = 0;
    S.results = null; S.tvResults = null;
    if (!initial) S._filterFresh = true;
    setFilterLiveStatus(`⏳ ${esc(T().updating_live)}`);
    recTimer = setTimeout(() => doRecommend(scroll), 100);
  }
  async function doRecommend(scroll, extraExclude) {
    clearTimeout(recTimer);
    const box = $("#results"); if (!box) return;
    const seq = ++recSeq;
    setFilterLiveStatus(`⏳ ${esc(T().updating_live)}`);
    box.innerHTML = `<h2 class="section-title">${T().recommending}</h2><div class="grid">${Array(10).fill('<div class="skeleton sk-card"></div>').join("")}</div>`;
    if (scroll) { S._filterFresh = false; box.scrollIntoView({ behavior: "smooth", block: "start" }); }
    const n = now(); const tv = S.mode === "tv";
    try {
      const w = S.useWeather && S.weather ? { weather_kind: S.weather.kind, weather_temp: S.weather.temp } : {};
      const recentKey = tv ? "recent_tv" : "recent_movie";
      const fActors = S.filters.actors || [], fDirectors = S.filters.directors || [];
      const hasPeople = (fActors.length + fDirectors.length) > 0;
      const isAllWorks = hasPeople && S.filters.person_scope === "all";
      const personNames = Object.fromEntries([...fActors, ...fDirectors].map(p => [String(p.id), p.name]));
      const payloadFilters = { ...S.filters, actors: fActors.map(p => p.id), directors: fDirectors.map(p => p.id),
        people_mode: S.filters.people_mode || "any", person_scope: S.filters.person_scope || "recommend",
        person_sort: S.filters.person_sort || "score", person_names: personNames };
      const reqN = isAllWorks ? 160 : (hasPeople ? 60 : 37);
      const exclList = isAllWorks ? [...(extraExclude || [])] : [...S.hidden, ...(extraExclude || [])];
      const common = { ...payloadFilters, ...w, discovery: S.discovery, seed: S.seed, round: S._round || 0, disliked: (S.hidden || []).slice(-40),
        recent: hasPeople ? [] : store.get(recentKey, []).slice(-80), mood: S.mood, strategy: S.strategy, device: S.device, companion: S.companion, ...n, n: reqN,
        lang: S.lang, region: S.region, exclude: exclList, only_new: S.onlyNew, prompt: (S.prompt || "").trim() || null };
      const res = tv
        ? await api("/api/tv/recommend", { method: "POST", body: JSON.stringify({ ...common, profile_id: S.tvProfileId }) })
        : await api("/api/recommend", { method: "POST", body: JSON.stringify({ ...common, profile_id: S.profileId,
            ml_user_id: S.profileId ? null : S.mlUser, partner_id: S.profileId && S.partner ? S.partner.id : null }) });
      if (seq !== recSeq) return;
      if (res.offline) { setFilterLiveStatus(""); box.innerHTML = `<div class="empty">⚠ ${T().offline}</div>`; return; }
      if (!res.items.length && extraExclude && extraExclude.length) {
        // every matching title has been shown: start a fresh shuffle instead of an empty page
        S._shown = []; S._round = 0; S.seed = Math.floor(Math.random() * 2e9) + 1;
        toast("🔁 " + T().all_seen);
        return doRecommend(false);
      }
      if (tv) S.tvResults = res; else S.results = res;
      if (!hasPeople) {
        // remember what was shown, so the next fresh request leans towards new titles
        store.set(recentKey, [...store.get(recentKey, []).filter(x => !res.items.some(i => i.tmdb_id === x)), ...res.items.map(i => i.tmdb_id)].slice(-80));
      }
      setFilterLiveStatus(S.filtersOpen ? esc(T().results_ready(res.items.length)) : "", S.filtersOpen);
      renderResults(res);
    } catch (e) { if (seq === recSeq) { setFilterLiveStatus(""); box.innerHTML = `<div class="empty">${errMsg(e)}</div>`; } }
  }

  function providerLogos(p, max = 3) {
    if (!p) return "";
    const list = [...(p.flatrate || []), ...(p.free || [])].slice(0, max);
    return list.map(x => x.logo ? `<img src="${x.logo}" alt="${esc(x.name)}" title="${esc(x.name)}" loading="lazy">` : "").join("");
  }
  function ratingBits(m) {
    const out = [];
    if (m.tmdb_rating) out.push(`<span class="rating"><span class="s">★</span>${m.tmdb_rating.toFixed(1)}</span>`);
    if (m.imdb) out.push(`<span class="rating"><span class="imdb">IMDb</span>${m.imdb.rating.toFixed(1)}</span>`);
    return out.join("");
  }
  function cardHTML(m, opts = {}) {
    const reasons = (m.reasons || []).map(reasonText).filter(Boolean).slice(0, 2);
    const leftBadge = m.watched
      ? `<span class="seen-pill">${esc(T().watched_badge)}</span>`
      : (m.match ? `<span class="m">${m.match}% ${T().match}</span>` : "<span></span>");
    return `<article class="card" data-id="${m.tmdb_id}" data-media="${m.media || "movie"}">
      <div class="pwrap">
        <img src="${m.poster || posterApi(m.tmdb_id, m.media)}" alt="" loading="lazy"
          data-fallback="${posterApi(m.tmdb_id, m.media)}" data-title="${esc(m.title)}">
        <div class="top-badges">${leftBadge}
          ${opts.hide ? `<span style="display:flex;gap:6px"><button class="hide-btn" data-seen="${m.tmdb_id}" data-media="${m.media || "movie"}" title="${T().mark_watched}">👁</button>
            <button class="hide-btn" data-hide="${m.tmdb_id}" title="${T().hide}">✕</button></span>` : ""}</div>
        <div class="provs">${providerLogos(m.providers)}</div>
        ${reasons.length ? `<div class="overlay">${reasons.map(r => `<div class="r">• ${esc(r)}</div>`).join("")}</div>` : ""}
      </div>
      <h4>${esc(m.title)}</h4>
      <div class="sub">${m.year || ""}${m.seasons && m.media === "tv" ? ` · ${m.seasons} ${T().season_word}` : ""}${m.rating ? `<span class="user-r">${stars(m.rating)}</span>` : ratingBits(m)}</div>
    </article>`;
  }

  function activeNonPersonBadgesHTML() {
    const t = T(), f = S.filters, chips = [];
    (f.genres || []).forEach(g => chips.push(`<span class="chip small act-fchip">✓ ${esc(gName(g))}<button type="button" data-rm-fkind="genre" data-rm-fval="${esc(g)}">✕</button></span>`));
    (f.exclude_genres || []).forEach(g => chips.push(`<span class="chip small act-fchip" style="color:#fecaca">⊘ ${esc(gName(g))}<button type="button" data-rm-fkind="exgenre" data-rm-fval="${esc(g)}">✕</button></span>`));
    (f.countries || []).forEach(c => chips.push(`<span class="chip small act-fchip">🌍 ${esc(t.countries[c] || c)}<button type="button" data-rm-fkind="country" data-rm-fval="${esc(c)}">✕</button></span>`));
    if (f.runtime_mode && f.runtime_mode !== "any") {
      const rl = (S.mode === "tv" ? t.lengths_tv : t.lengths)[f.runtime_mode] || f.runtime_mode;
      chips.push(`<span class="chip small act-fchip">⏱ ${esc(rl)}<button type="button" data-rm-fkind="runtime">✕</button></span>`);
    }
    if (f.min_rating) chips.push(`<span class="chip small act-fchip">★ ${f.min_rating}+<button type="button" data-rm-fkind="rating">✕</button></span>`);
    if (f.year_from || f.year_to) chips.push(`<span class="chip small act-fchip">📅 ${f.year_from || "…"}–${f.year_to || "…"}<button type="button" data-rm-fkind="years">✕</button></span>`);
    if (f.only_watchlist) chips.push(`<span class="chip small act-fchip">🔖 Watchlist<button type="button" data-rm-fkind="wl">✕</button></span>`);
    return chips.join("");
  }

  function renderResults(res) {
    const box = $("#results"); if (!box) return;
    const t = T(); const items = res.items || [];
    const tv = S.mode === "tv";
    const hasPeople = ((S.filters.actors?.length || 0) + (S.filters.directors?.length || 0)) > 0;
    const isAllWorks = hasPeople && S.filters.person_scope === "all";
    const pStats = res.person_stats;
    if (!items.length) {
      const showAllBtn = hasPeople && !isAllWorks && pStats?.watched_hidden > 0
        ? `<div style="margin-top:14px"><button type="button" class="btn btn-primary" data-set-pscope="all">${esc(t.show_all_works(pStats.total, pStats.watched_hidden))}</button></div>`
        : "";
      box.innerHTML = `<div class="empty">${t.no_results}<br><small style="color:var(--dim)">${t.loosen}</small>${showAllBtn}</div>`;
      return;
    }
    const [f, ...rest] = items;
    const reasons = (f.reasons || []).map(reasonText).filter(Boolean);
    const moodLbl = t.moods[res.context.effective_mood]?.[0] || "";
    const personBar = hasPeople ? `<div class="res-person-bar">
      <div class="seg" data-rscope>
        <button type="button" data-set-pscope="recommend" class="${!isAllWorks ? "on" : ""}">${t.person_scope_rec}</button>
        <button type="button" data-set-pscope="all" class="${isAllWorks ? "on" : ""}">${tv ? t.person_scope_all_tv : t.person_scope_all}${pStats?.total ? ` (${pStats.total})` : ""}</button>
      </div>
      ${!isAllWorks && pStats?.watched_hidden > 0 ? `<button type="button" class="chip small live-pill" data-set-pscope="all">${esc(t.show_all_works(pStats.total, pStats.watched_hidden))}</button>` : ""}
      ${isAllWorks ? `<span style="color:var(--muted)">${t.person_sort_label}</span>
        <div class="seg">${Object.entries(t.person_sorts).map(([sk, sl]) =>
          `<button type="button" data-set-psort="${sk}" class="${(S.filters.person_sort || "score") === sk ? "on" : ""}">${sl}</button>`).join("")}</div>
        <span class="chip small">${esc(t.total_works(items.length))}</span>` : ""}
    </div>` : "";
    const pPlan = res.prompt_plan;
    const pSrcKey = (pPlan?.source || "").split(":")[0];
    const pSrcLbl = t.ai_source_labels?.[pSrcKey] || pPlan?.source || "";
    const promptChip = pPlan ? `<span class="chip accent small act-fchip">✨ “${esc(pPlan.summary)}” · ${esc(pSrcLbl)}<button type="button" data-rm-prompt>✕</button></span>` : "";
    box.innerHTML = `
      <h2 class="section-title"><span class="num">3</span>${t.results_title}
        <span class="chip accent small">${MOOD_EMOJI[res.context.effective_mood] || ""} ${moodLbl}</span>
        ${promptChip}
        ${(S.filters.directors || []).map(p => personTagHTML(p, "director", true)).join("")}
        ${(S.filters.actors || []).map(p => personTagHTML(p, "actor", true)).join("")}
        ${activeNonPersonBadgesHTML()}
        ${res.user?.kind && res.user.kind !== "guest" ? `<span class="chip small">${esc(res.user.name || "")}</span>` : ""}
        <span style="flex:1"></span>${!isAllWorks ? `<button class="btn btn-ghost" id="btnReroll">🔄 ${t.reroll}</button>` : ""}</h2>
      ${personBar}
      <div class="featured">
        <div class="bd" style="background-image:url('${f.backdrop || f.poster || ""}')"></div>
        <div class="inner">
          <img class="poster" src="${f.poster || posterApi(f.tmdb_id, f.media, "w500")}" alt=""
            data-fallback="${posterApi(f.tmdb_id, f.media, "w500")}" data-title="${esc(f.title)}">
          <div>
            <span class="badge-match">${f.watched ? esc(t.watched_badge) + (f.rating ? " · " + stars(f.rating) : "") : `● ${f.match}% ${t.match}`}</span>
            <h2>${esc(f.title)}</h2>
            <div class="meta-line">${f.year || ""}<i class="dot"></i>${f.media === "tv" ? `${f.seasons ? f.seasons + " " + t.season_word + " · " : ""}${runtime(f.runtime)} ${t.per_episode}` : runtime(f.runtime)}<i class="dot"></i>${(f.genres || []).slice(0, 3).map(gName).join(" / ")}
              ${ratingBits(f) ? `<i class="dot"></i>${ratingBits(f)}` : ""}</div>
            <p>${esc(f.overview || "")}</p>
            <div class="reasons" style="margin-bottom:16px">${reasons.map(r => `<span class="chip small">${esc(r)}</span>`).join("")}</div>
            <div class="btn-row">
              <button class="btn btn-primary" data-open="${f.tmdb_id}" data-media="${f.media || "movie"}" data-trailer="1">▶ ${t.trailer}</button>
              <button class="btn btn-ghost" data-open="${f.tmdb_id}" data-media="${f.media || "movie"}">${t.details}</button>
              <button class="btn btn-ghost" data-seen="${f.tmdb_id}" data-media="${f.media || "movie"}">👁 ${t.mark_watched}</button>
              ${!isAllWorks ? `<button class="btn btn-ghost" data-hide="${f.tmdb_id}">✕ ${t.hide}</button>` : ""}
            </div>
          </div>
        </div>
      </div>
      <div class="grid">${rest.map(m => cardHTML(m, { hide: !isAllWorks })).join("")}</div>
      ${!isAllWorks ? `<div style="text-align:center;margin-top:30px"><button class="btn btn-ghost" id="btnMore">↻ ${t.more}</button></div>` : ""}`;
    const reroll = () => {
      S._shown = [...new Set([...(S._shown || []), ...items.map(i => i.tmdb_id)])].slice(-300);
      S.seed = Math.floor(Math.random() * 2e9) + 1;
      S._round = (S._round || 0) + 1;
      doRecommend(true, S._shown);
    };
    const btnMore = $("#btnMore"); if (btnMore) btnMore.onclick = reroll;
    const btnReroll = $("#btnReroll"); if (btnReroll) btnReroll.onclick = reroll;
    S._reroll = isAllWorks ? null : reroll;
    let fab = document.getElementById("fabReroll");
    if (!fab) { fab = document.createElement("button"); fab.id = "fabReroll"; fab.className = "fab"; document.body.appendChild(fab);
      fab.onclick = () => S._reroll && S._reroll(); }
    fab.textContent = "🔄 " + t.reroll; fab.style.display = isAllWorks ? "none" : "";
  }

  // ------------------------------------------------------------------ modal / details
  async function openMovie(id, autoplay, media = "movie") {
    const modal = $("#modal"), body = $("#modalBody");
    modal.classList.add("open"); document.body.style.overflow = "hidden";
    body.innerHTML = `<div class="skeleton" style="height:380px;border-radius:24px 24px 0 0"></div><div style="padding:30px"><div class="skeleton" style="height:20px;width:60%"></div></div>`;
    const param = media === "tv" ? "tv=" : "movie=";
    if (location.hash.indexOf(param) < 0) history.pushState({ modal: true }, "", location.hash.split("?")[0] + "?" + param + id);
    try {
      const q = new URLSearchParams({ lang: S.lang, region: S.region });
      const pid = media === "tv" ? S.tvProfileId : S.profileId; if (pid) q.set("profile_id", pid);
      const d = await api(media === "tv" ? `/api/tv/${id}?${q}` : `/api/movie/${id}?${q}`);
      body.innerHTML = detailHTML(d, autoplay);
      bindLog(d);
      body.querySelectorAll("[data-video]").forEach(b => b.onclick = () => {
        $("#trailerBox").innerHTML = ytFrame(b.dataset.video, true);
        body.querySelectorAll(".vid-chip").forEach(x => x.classList.toggle("on", x === b));
      });
      loadSimilar(id, media);
    } catch (e) { body.innerHTML = `<div class="empty">${errMsg(e)}</div>`; }
  }
  const ytFrame = (key, auto) => `<iframe src="https://www.youtube-nocookie.com/embed/${key}?rel=0&modestbranding=1&playsinline=1&hl=${S.lang}${auto ? "&autoplay=1" : ""}"
    loading="lazy" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen referrerpolicy="strict-origin-when-cross-origin" title="Trailer"></iframe>`;
  function closeModal(fromPop) {
    const modal = $("#modal"); if (!modal.classList.contains("open")) return;
    modal.classList.remove("open"); document.body.style.overflow = ""; $("#modalBody").innerHTML = "";
    if (!fromPop && /[?&](movie|tv)=/.test(location.hash)) history.back();
  }
  function providerBlock(p) {
    const t = T();
    if (!p || !(p.flatrate.length || p.rent.length || p.buy.length || p.free.length)) return `<p style="color:var(--muted)">${t.no_providers}</p>`;
    const grp = (k) => p[k].length ? `<div class="prov-group"><small>${t[k]}</small><div class="prov-list">${p[k].map(x =>
      `<a class="prov" href="${p.link || "#"}" target="_blank" rel="noopener">${x.logo ? `<img src="${x.logo}" alt="">` : ""}${esc(x.name)}</a>`).join("")}</div></div>` : "";
    return grp("flatrate") + grp("free") + grp("rent") + grp("buy") + `<div class="attr">${esc(t.attribution_jw)}</div>`;
  }
  function detailHTML(d, autoplay) {
    const t = T();
    const scores = [];
    if (d.user?.rating) scores.push(`<div class="score you"><small>${t.your_rating}</small><b>${stars(d.user.rating)}</b><span>${d.user.watched_date || ""} ${d.user.liked ? "❤" : ""}</span></div>`);
    else if (d.pred_rating) scores.push(`<div class="score you"><small>${t.predicted}</small><b>★ ${d.pred_rating}</b><span>SVD</span></div>`);
    if (d.tmdb_rating) scores.push(`<div class="score"><small>TMDB</small><b>${d.tmdb_rating}</b><span>${(d.tmdb_votes || 0).toLocaleString()} ${t.votes}</span></div>`);
    if (d.imdb) scores.push(`<div class="score"><small>IMDb</small><b>${d.imdb.rating}</b><span>${d.imdb.votes.toLocaleString()} ${t.votes}</span></div>`);
    if (d.rotten_tomatoes) scores.push(`<div class="score"><small>Rotten Tomatoes</small><b>${esc(d.rotten_tomatoes)}</b></div>`);
    if (d.metacritic) scores.push(`<div class="score"><small>Metacritic</small><b>${esc(d.metacritic)}</b></div>`);
    if (d.letterboxd_url) scores.push(`<a class="score lb" href="${d.letterboxd_url}" target="_blank" rel="noopener"><small>Letterboxd</small>
      <b>${d.user?.rating ? "★ " + d.user.rating : "↗"}</b><span>${d.user?.rating ? T().your_rating : T().lb_avg}</span></a>`);
    if (d.movielens) scores.push(`<div class="score"><small>MovieLens</small><b>${d.movielens.avg}</b><span>${d.movielens.count} ${t.votes}</span></div>`);
    const tv = d.media === "tv";
    const dirHtml = (d.director_list || []).length
      ? d.director_list.map(p => p.id
          ? `<button type="button" class="dir-chip" data-pick-person="${p.id}" data-pick-role="director" data-pick-name="${esc(p.name)}" data-pick-photo="${esc(p.photo || "")}" data-pick-media="${tv ? "tv" : "movie"}" title="${esc(t.pick_director_tip)}">🎬 ${esc(p.name)}</button>`
          : esc(p.name)).join(" ")
      : esc((d.directors || []).join(", "));
    const facts = [
      [tv ? t.creators : t.director, dirHtml, true],
      ...(tv ? [[t.season_list, d.seasons ? `${d.seasons} ${t.season_word} · ${d.episodes || "?"} ${t.episodes}` : null], [t.status, d.status],
        [t.network, (d.networks || []).map(n => n.name).join(", ")],
        [t.next_ep, d.next_episode ? `S${d.next_episode.season}E${d.next_episode.episode} · ${d.next_episode.date || ""}` : null]] : []), [t.writers, (d.writers || []).join(", ")],
      [t.release, d.release_date], [t.language, (d.languages || []).slice(0, 3).join(", ")],
      [t.budget, money(d.budget)], [t.revenue, money(d.revenue)],
    ].filter(x => x[1]);
    return `
      <div class="d-hero">
        <div class="bd" style="background-image:url('${d.backdrop || d.poster || ""}')"></div>
        <div class="inner">
          <img class="poster" src="${d.poster || posterApi(d.tmdb_id, d.media, "w500")}" alt=""
            data-fallback="${posterApi(d.tmdb_id, d.media, "w500")}" data-title="${esc(d.title)}">
          <div>
            <div class="meta-line">${d.year || ""}${d.certification ? `<i class="dot"></i><span class="chip small">${esc(d.certification)}</span>` : ""}<i class="dot"></i>${runtime(d.runtime)}${tv ? " " + t.per_episode : ""}
              ${d.in_watchlist ? `<i class="dot"></i><span class="chip accent small">🔖 ${t.in_watchlist}</span>` : ""}</div>
            <h2>${esc(d.title)}</h2>
            ${d.original_title && d.original_title !== d.title ? `<div style="color:var(--muted);margin-bottom:6px">${esc(d.original_title)}</div>` : ""}
            ${d.tagline ? `<div class="tagline">“${esc(d.tagline)}”</div>` : ""}
            <div class="reasons">${(d.genres || []).map(g => `<span class="chip small">${esc(gName(g))}</span>`).join("")}</div>
          </div>
        </div>
      </div>
      <div class="d-body">
        <div>
          <h3>${t.ratings}</h3><div class="score-row">${scores.join("")}</div>
          <h3>${t.overview}</h3><p>${esc(d.overview || "—")}</p>
          ${d.user?.review ? `<h3>Letterboxd</h3><p style="font-style:italic">“${esc(d.user.review)}”</p>` : ""}
          ${d.trailer ? `<h3>${t.trailer}</h3><div class="trailer" id="trailerBox">${ytFrame(d.trailer, autoplay)}</div>
            ${(d.videos || []).length > 1 ? `<div class="reasons" style="margin-top:10px">${d.videos.slice(0, 6).map((v, i) =>
              `<button class="chip small vid-chip ${v.key === d.trailer ? "on" : ""}" data-video="${v.key}">▶ ${esc(v.type)}${v.lang ? " · " + esc(v.lang.toUpperCase()) : ""}</button>`).join("")}</div>` : ""}` : ""}
          ${tv && (d.season_list || []).length ? `<h3>${t.season_list}</h3><div class="row-scroll" style="grid-auto-columns:110px">${d.season_list.map(s => `<div style="text-align:center">
            ${s.poster ? `<img src="${s.poster}" alt="" loading="lazy" style="width:110px;aspect-ratio:2/3;object-fit:cover;border-radius:10px;background:var(--card2)">` : `<div class="skeleton" style="aspect-ratio:2/3"></div>`}
            <div style="font-size:12px;font-weight:700;margin-top:6px">${esc(s.name)}</div><div style="font-size:11px;color:var(--muted)">${s.episodes || ""} ${t.episodes} · ${s.year || ""}</div></div>`).join("")}</div>` : ""}
          ${(d.cast || []).length ? `<h3>${t.cast}</h3><div class="cast">${d.cast.map(c => `<div class="p ${c.id ? "clickable" : ""}" ${c.id ? `data-pick-person="${c.id}" data-pick-role="actor" data-pick-name="${esc(c.name)}" data-pick-photo="${esc(c.photo || "")}" data-pick-media="${tv ? "tv" : "movie"}" title="${esc(t.pick_actor_tip)}"` : ""}>
            ${c.photo ? `<img src="${c.photo}" alt="" loading="lazy">` : `<div class="ph">👤</div>`}<b>${esc(c.name)}</b><span>${esc(c.character || "")}</span></div>`).join("")}</div>` : ""}
        </div>
        <div>
          ${tv || S.profileId ? logBlock(d) : ""}
          <h3>${t.where_to_watch} · ${S.region}</h3>${providerBlock(d.providers)}
          ${facts.length ? `<h3>${t.info}</h3><dl class="facts">${facts.map(([k, v, raw]) => `<dt>${k}</dt><dd>${raw ? v : esc(v)}</dd>`).join("")}</dl>` : ""}
          ${(d.keywords || []).length ? `<h3>${t.keywords}</h3><div class="reasons">${d.keywords.map(k => `<span class="chip small">${esc(k)}</span>`).join("")}</div>` : ""}
          <h3>${t.open_on}</h3><div class="links">
            ${d.letterboxd_url ? `<a class="btn btn-ghost" href="${d.letterboxd_url}" target="_blank" rel="noopener">Letterboxd ↗</a>` : ""}
            ${d.imdb_url ? `<a class="btn btn-ghost" href="${d.imdb_url}" target="_blank" rel="noopener">IMDb ↗</a>` : ""}
            <a class="btn btn-ghost" href="${d.tmdb_url}" target="_blank" rel="noopener">TMDB ↗</a>
          </div>
        </div>
      </div>
      <div style="padding:0 34px 34px"><h3 style="font-size:13px;text-transform:uppercase;letter-spacing:.1em;color:var(--dim)">${t.similar}</h3>
        <div class="row-scroll" id="similarRow">${Array(6).fill('<div class="skeleton sk-card"></div>').join("")}</div></div>`;
  }
  function logBlock(d) {
    const t = T(); const r = d.user?.rating || 0;
    return `<h3>${t.log_title}</h3><div class="glass" style="padding:14px;border-radius:14px">
      <div class="star-pick" id="starPick">${[1, 2, 3, 4, 5].map(i => `<button data-star="${i}" class="${r >= i ? "on" : r >= i - 0.5 ? "half" : ""}">★</button>`).join("")}
        <span id="starVal" style="margin-left:8px;color:var(--muted);font-weight:700">${r ? r : ""}</span></div>
      <div class="btn-row" style="margin-top:12px">
        <button class="btn btn-primary" id="logWatched">✓ ${t.mark_watched}</button>
        <button class="btn btn-ghost" id="logWl">🔖 ${t.add_watchlist}</button>
        ${d.user || d.in_watchlist ? `<button class="btn btn-ghost" id="logRm">${t.remove}</button>` : ""}
      </div></div>`;
  }
  function bindLog(d) {
    const pick = $("#starPick"); if (!pick) return;
    let rating = d.user?.rating || null;
    pick.querySelectorAll("[data-star]").forEach(b => b.onclick = e => {
      const i = +b.dataset.star; const half = e.offsetX < b.offsetWidth / 2;
      rating = half ? i - 0.5 : i;
      pick.querySelectorAll("[data-star]").forEach(x => { const v = +x.dataset.star; x.className = rating >= v ? "on" : rating >= v - 0.5 ? "half" : ""; });
      $("#starVal").textContent = rating;
    });
    const send = async status => {
      try {
        if (d.media === "tv") {
          const p = await api("/api/tv/log", { method: "POST", body: JSON.stringify({ profile_id: S.tvProfileId || "me", tmdb_id: d.tmdb_id, rating, status }) });
          S.tvProfile = p; S.tvProfileId = p.id; store.set("tvProfile", p.id); S.tvResults = null;
        } else {
          S.profile = await api("/api/movie/log", { method: "POST", body: JSON.stringify({ profile_id: S.profileId, tmdb_id: d.tmdb_id, rating, status }) });
          S.results = null;
          if (status === "watched") document.querySelectorAll(`.card[data-id="${d.tmdb_id}"]`).forEach(c => c.remove());
        }
        toast("✓ " + T().saved);
      } catch (e) { toast(errMsg(e)); }
    };
    $("#logWatched").onclick = () => send("watched");
    $("#logWl").onclick = () => send("watchlist");
    const rm = $("#logRm"); if (rm) rm.onclick = () => send("remove");
  }

  async function loadSimilar(id, media) {
    try {
      const q = new URLSearchParams({ lang: S.lang, region: S.region });
      const pid = media === "tv" ? S.tvProfileId : S.profileId; if (pid) q.set("profile_id", pid);
      const list = await api(media === "tv" ? `/api/tv/${id}/similar?${q}` : `/api/movie/${id}/similar?${q}`);
      const row = $("#similarRow"); if (row) row.innerHTML = list.map(m => cardHTML(m)).join("") || `<span style="color:var(--muted)">—</span>`;
    } catch { const row = $("#similarRow"); if (row) row.innerHTML = ""; }
  }

  // ------------------------------------------------------------------ profile
  const profileSwitch = () => `<div class="tabs" style="margin-bottom:24px">
      <button data-pmode="movie" class="${S.pmode !== "tv" ? "on" : ""}">🎬 ${T().tab_movies}</button>
      <button data-pmode="tv" class="${S.pmode === "tv" ? "on" : ""}">📺 ${T().tab_series}</button></div>`;
  function bindProfileSwitch() {
    document.querySelectorAll("[data-pmode]").forEach(b => b.onclick = () => { S.pmode = b.dataset.pmode; renderProfile(); });
  }
  async function renderTvProfile() {
    const t = T();
    if (!S.tvProfileId) {
      $("#app").innerHTML = profileSwitch() + `<div class="empty"><div style="font-size:54px">📺</div><p>${t.tv_profile_empty}</p><a class="btn btn-primary" href="#/series">${t.nav_series}</a></div>`;
      return bindProfileSwitch();
    }
    if (!S.tvProfile) { try { S.tvProfile = await api(`/api/tv/profile/${S.tvProfileId}`); } catch { S.tvProfileId = null; store.set("tvProfile", null); return renderTvProfile(); } }
    const p = S.tvProfile, st = p.stats; const maxG = Math.max(1, ...st.top_genres.map(g => g[1]));
    const tab = S.tvTab || "history"; const list = tab === "history" ? p.shows : p.watchlist;
    $("#app").innerHTML = profileSwitch() + `
      <div class="p-head"><div class="avatar">${esc(initial(p.display_name))}</div>
        <div style="flex:1"><h1>${esc(p.display_name || "")}</h1><div class="row-mini">
          ${p.sources.filter(s => s !== "serializd").map(s => `<span class="chip small">${s.toUpperCase()}</span>`).join("")}</div></div></div>
      <div class="stats">
        <div class="stat"><b>${st.shows}</b><span>${t.stats_shows}</span></div>
        <div class="stat"><b>${st.rated}</b><span>${t.stats_rated}</span></div>
        <div class="stat"><b>${st.avg_rating ?? "–"}</b><span>${t.stats_avg} ★</span></div>
        <div class="stat"><b>${st.watchlist}</b><span>${t.stats_watchlist} 🔖</span></div>
      </div>
      ${st.top_genres.length ? `<div class="charts"><div class="glass chart"><h4>${t.top_genres}</h4><div class="bars">${st.top_genres.slice(0, 6).map(([g, c]) =>
        `<div class="bar"><span>${esc(gName(g))}</span><div class="t"><i style="width:${(c / maxG) * 100}%"></i></div><em>${c}</em></div>`).join("")}</div></div></div>` : ""}
      <div class="tabs"><button data-ttab="history" class="${tab === "history" ? "on" : ""}">📺 ${t.history} (${p.shows.length})</button>
        <button data-ttab="watchlist" class="${tab === "watchlist" ? "on" : ""}">🔖 Watchlist (${p.watchlist.length})</button></div>
      <div class="grid">${list.slice(0, 120).map(m => cardHTML(m)).join("") || `<div class="empty">—</div>`}</div>`;
    document.querySelectorAll("[data-ttab]").forEach(b => b.onclick = () => { S.tvTab = b.dataset.ttab; renderTvProfile(); });
    bindProfileSwitch();
  }

  async function renderProfile() {
    const t = T();
    if (S.pmode === "tv") return renderTvProfile();
    if (!S.profileId) {
      $("#app").innerHTML = profileSwitch() + `<div class="empty"><div style="font-size:54px">🎞️</div><p>${t.profile_empty}</p><a class="btn btn-primary" href="#/">${t.go_connect}</a></div>`;
      return bindProfileSwitch();
    }
    if (!S.profile) {
      $("#app").innerHTML = `<div class="skeleton" style="height:200px"></div>`;
      try { S.profile = await api(`/api/profile/${S.profileId}`); } catch { S.profileId = null; store.set("profile", null); return renderProfile(); }
    }
    const p = S.profile, st = p.stats;
    const maxH = Math.max(1, ...Object.values(st.histogram));
    const maxG = Math.max(1, ...st.top_genres.map(g => g[1]));
    const maxD = Math.max(1, ...st.decades.map(d => d[1]));
    const tab = S.profileTab || "history";
    const list = tab === "history" ? p.films : p.watchlist;
    $("#app").innerHTML = profileSwitch() + `
      <div class="p-head">
        <div class="avatar">${esc(initial(p.display_name))}</div>
        <div style="flex:1"><h1>${esc(p.display_name || p.username)}</h1>
          <div class="row-mini">${p.username ? `<a href="https://letterboxd.com/${encodeURIComponent(p.username)}/" target="_blank" rel="noopener">letterboxd.com/${esc(p.username)} ↗</a>` : ""}
          ${p.sources.map(s => `<span class="chip small">${s.toUpperCase()}</span>`).join("")}</div></div>
        <div class="btn-row">
          ${p.username ? `<button class="btn btn-ghost" id="btnRefresh">↻ ${t.refresh}</button>` : ""}
          <label class="btn btn-primary" id="drop">⬆ ${t.import_more}<input type="file" id="fileIn" accept=".zip,.csv" hidden></label>
        </div>
      </div>
      ${!p.sources.includes("export") ? `<div class="note">ℹ ${t.rss_note} <a href="https://letterboxd.com/settings/data/" target="_blank" rel="noopener"><u>${t.export_link}</u></a></div>` : ""}
      <div class="stats">
        <div class="stat"><b>${st.films}</b><span>${t.stats_films}</span></div>
        <div class="stat"><b>${st.rated}</b><span>${t.stats_rated}</span></div>
        <div class="stat"><b>${st.avg_rating ?? "–"}</b><span>${t.stats_avg} ★</span></div>
        <div class="stat"><b>${st.liked}</b><span>${t.stats_liked} ❤</span></div>
        <div class="stat"><b>${st.watchlist}</b><span>${t.stats_watchlist} 🔖</span></div>
      </div>
      <div class="charts">
        <div class="glass chart"><h4>${t.rating_dist}</h4><div class="hist">${Object.entries(st.histogram).map(([k, v]) =>
          `<div title="${v}"><i style="height:${(v / maxH) * 100}%"></i><span>${(+k) % 1 ? "½" : k.replace(".0", "")}</span></div>`).join("")}</div></div>
        <div class="glass chart"><h4>${t.top_genres}</h4><div class="bars">${st.top_genres.slice(0, 6).map(([g, c]) =>
          `<div class="bar"><span>${esc(gName(g))}</span><div class="t"><i style="width:${(c / maxG) * 100}%"></i></div><em>${c}</em></div>`).join("")}</div></div>
        <div class="glass chart"><h4>${t.fav_genres}</h4><div class="bars">${st.genre_avg.slice(0, 6).map(([g, a]) =>
          `<div class="bar"><span>${esc(gName(g))}</span><div class="t"><i style="width:${(a / 5) * 100}%"></i></div><em>★${a}</em></div>`).join("") || "—"}</div></div>
        <div class="glass chart"><h4>${t.decades}</h4><div class="bars">${st.decades.slice(-6).map(([d, c]) =>
          `<div class="bar"><span>${d}s</span><div class="t"><i style="width:${(c / maxD) * 100}%"></i></div><em>${c}</em></div>`).join("")}</div></div>
      </div>
      <div class="tabs"><button data-tab="history" class="${tab === "history" ? "on" : ""}">🎞 ${t.history} (${p.films.length})</button>
        <button data-tab="watchlist" class="${tab === "watchlist" ? "on" : ""}">🔖 Watchlist (${p.watchlist.length})</button></div>
      <div class="grid">${list.slice(0, 120).map(m => cardHTML(m)).join("") || `<div class="empty">—</div>`}</div>`;
    document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { S.profileTab = b.dataset.tab; renderProfile(); });
    bindProfileSwitch();
    const rf = $("#btnRefresh");
    if (rf) rf.onclick = async () => { rf.disabled = true; try { S.profile = await api(`/api/profile/${S.profileId}/refresh`, { method: "POST" }); S.results = null; renderProfile(); } catch (e) { toast(errMsg(e)); rf.disabled = false; } };
    bindUpload();
  }

  // ------------------------------------------------------------------ search
  function renderSearch() {
    const t = T();
    $("#app").innerHTML = `<div class="tabs"><button data-smode="movie" class="${S.smode !== "tv" ? "on" : ""}">🎬 ${t.tab_movies}</button>
      <button data-smode="tv" class="${S.smode === "tv" ? "on" : ""}">📺 ${t.tab_series}</button></div>
      <div class="search-bar"><input class="input" id="q" placeholder="${t.search_ph}" autocomplete="off" value="${esc(S.lastQ || "")}"></div>
      <div id="sres"><div class="empty">${t.search_empty}</div></div>`;
    const q = $("#q"); q.focus();
    let h;
    q.oninput = () => { clearTimeout(h); h = setTimeout(() => runSearch(q.value), 300); };
    if (S.lastQ) runSearch(S.lastQ);
    document.querySelectorAll("[data-smode]").forEach(b => b.onclick = () => { S.smode = b.dataset.smode; renderSearch(); });
  }
  async function runSearch(q) {
    S.lastQ = q; const box = $("#sres");
    if (q.trim().length < 2) { box.innerHTML = `<div class="empty">${T().search_empty}</div>`; return; }
    box.innerHTML = `<div class="grid">${Array(8).fill('<div class="skeleton sk-card"></div>').join("")}</div>`;
    try {
      const list = await api(`${S.smode === "tv" ? "/api/tv-search" : "/api/search"}?${new URLSearchParams({ q, lang: S.lang })}`);
      box.innerHTML = list.length ? `<div class="grid">${list.map(m => cardHTML(m)).join("")}</div>` : `<div class="empty">${T().no_results}</div>`;
    } catch (e) { box.innerHTML = `<div class="empty">${errMsg(e)}</div>`; }
  }

  // ------------------------------------------------------------------ about
  function renderAbout() {
    const tr = S.lang === "tr";
    $("#app").innerHTML = `<article class="about">
      <h1>${T().about_title}</h1>
      <p>${tr ? "CineMood; içerik tabanlı filtreleme, işbirlikçi filtreleme (SVD) ve bağlam farkındalığını birleştiren hibrit bir öneri sistemidir. Letterboxd profilin, ruh halin ve izleme ortamın birlikte değerlendirilir."
              : "CineMood is a hybrid recommender that blends content-based filtering, collaborative filtering (SVD) and context awareness. Your Letterboxd profile, your mood and your viewing setting are combined."}</p>
      <div class="pipeline">
        <div><b>1 · ${tr ? "Profil" : "Profile"}</b>${tr ? "Letterboxd RSS + dışa aktarım (puan, beğeni, geçmiş, watchlist) TMDB kimliklerine eşlenir." : "Letterboxd RSS + export (ratings, likes, history, watchlist) are mapped to TMDB ids."}</div>
        <div><b>2 · ${tr ? "Aday havuzu" : "Candidates"}</b>${tr ? "MovieLens kataloğu + TMDB önerileri, keşif (mood türleri), trendler ve watchlist." : "MovieLens catalog + TMDB recommendations, discover (mood genres), trending and watchlist."}</div>
        <div><b>3 · ${tr ? "Hibrit skor" : "Hybrid score"}</b>${tr ? "TF-IDF zevk vektörü, SVD fold-in tahmini, kalite (Bayes ort.), dış sinyal; profil büyüklüğüne göre uyarlanan ağırlıklar." : "TF-IDF taste vector, SVD fold-in prediction, quality (Bayesian avg.), external signal; weights adapt to profile size."}</div>
        <div><b>4 · ${tr ? "Bağlam" : "Context"}</b>${tr ? "Ruh hali kuralları + anket öncülleri (gün dilimi, mevsim, hafta sonu, cihaz, kişi) + DePaul + cihaz-süre Bayes önceliği." : "Mood rules + survey priors (daypart, season, weekend, device, companion) + DePaul + device-runtime Bayesian prior."}</div>
        <div><b>📺 ${tr ? "Diziler" : "Series"}</b>${tr ? "CSV ve yerel puanlar → TF-IDF zevk vektörü + TMDB öneri grafiği (item-item) + kalite + bağlam (bölüm süresi)." : "CSV & local ratings → TF-IDF taste vector + TMDB recommendation graph (item-item) + quality + context (episode length)."}</div>
        <div><b>🎛 ${tr ? "Filtreler" : "Filters"}</b>${tr ? "Süre (kısa film dahil), tür dahil/hariç, ülke, yıl aralığı ve minimum puan hem yerel katalogda hem TMDB keşif sorgularında uygulanır." : "Length (incl. short films), genre include/exclude, country, year range and min rating apply to both the local catalog and TMDB discover queries."}</div>
        <div><b>5 · ${tr ? "Çeşitlilik" : "Diversity"}</b>${tr ? "MMR yeniden sıralama ile birbirine çok benzeyen filmler elenir; her öneri için açıklama üretilir." : "MMR re-ranking removes near-duplicates; an explanation is generated for every pick."}</div>
      </div>
      <h2>${tr ? "Veri kaynakları" : "Data sources"}</h2>
      <ul>
        <li><b>MovieLens</b> — ${tr ? "puanlar (SVD eğitimi)" : "ratings (SVD training)"}; ${esc(T().attribution_ml)}</li>
        <li><b>TMDB</b> — ${tr ? "meta veri, poster, fragman, oyuncular, öneriler" : "metadata, posters, trailers, cast, recommendations"}. ${esc(T().attribution_tmdb)}</li>
        <li><b>JustWatch</b> (${tr ? "TMDB üzerinden" : "via TMDB"}) — ${tr ? "nereden izlenir" : "where to watch"}.</li>
        <li><b>IMDb</b> — ${tr ? "resmi ticari olmayan veri seti (title.ratings)" : "official non-commercial dataset (title.ratings)"}.</li>
        <li><b>Letterboxd</b> — ${esc(T().attribution_lb)}</li>
        <li><b>DePaul InCarMusic/Movie context</b> & <b>${tr ? "Bağlamsal öneri anketi" : "Contextual recommendation survey"}</b> — ${tr ? "bağlam öncülleri" : "context priors"}.</li>
      </ul>
      <p style="color:var(--dim)">${esc(T().personal)}</p>
    </article>`;
  }

  // ------------------------------------------------------------------ router
  function route() {
    const [path, query] = (location.hash || "#/").split("?");
    const fab = document.getElementById("fabReroll"); if (fab) fab.style.display = "none";
    renderShell();
    if (path === "#/profile") renderProfile();
    else if (path === "#/search") renderSearch();
    else if (path === "#/about") renderAbout();
    else if (path === "#/series") renderDiscover("tv");
    else renderDiscover("movie");
    const qs = new URLSearchParams(query || ""); const mid = qs.get("movie"), tid = qs.get("tv");
    if ((mid || tid) && !$("#modal").classList.contains("open")) openMovie(mid || tid, false, tid ? "tv" : "movie");
    if (!mid && !tid) closeModal(true);
    window.scrollTo({ top: 0 });
  }

  // ------------------------------------------------------------------ global events
  document.addEventListener("click", e => {
    const setScope = e.target.closest("[data-set-pscope]");
    if (setScope) {
      e.preventDefault(); e.stopPropagation();
      S.filters.person_scope = setScope.dataset.setPscope;
      saveFilters(true, true);
      return;
    }
    const setSort = e.target.closest("[data-set-psort]");
    if (setSort) {
      e.preventDefault(); e.stopPropagation();
      S.filters.person_sort = setSort.dataset.setPsort;
      saveFilters(true, true);
      return;
    }
    const rmPrompt = e.target.closest("[data-rm-prompt]");
    if (rmPrompt) {
      e.preventDefault(); e.stopPropagation();
      S.prompt = "";
      const pb = $("#aiPromptBox");
      if (pb) { pb.outerHTML = aiPromptBox(S.mode === "tv"); bindAiPrompt(S.mode === "tv"); }
      syncMoodPromptState();
      recommend();
      return;
    }
    const rmF = e.target.closest("[data-rm-fkind]");
    if (rmF) {
      e.preventDefault(); e.stopPropagation();
      const k = rmF.dataset.rmFkind, v = rmF.dataset.rmFval, f = S.filters;
      if (k === "genre") f.genres = (f.genres || []).filter(x => x !== v);
      else if (k === "exgenre") f.exclude_genres = (f.exclude_genres || []).filter(x => x !== v);
      else if (k === "country") f.countries = (f.countries || []).filter(x => x !== v);
      else if (k === "runtime") f.runtime_mode = "any";
      else if (k === "rating") f.min_rating = null;
      else if (k === "years") { f.year_from = null; f.year_to = null; }
      else if (k === "wl") f.only_watchlist = false;
      saveFilters(true, true);
      return;
    }
    const rmP = e.target.closest("[data-rm-person]");
    if (rmP) {
      e.preventDefault(); e.stopPropagation();
      removePersonFilter(rmP.dataset.rmRole, +rmP.dataset.rmPerson);
      return;
    }
    const pickP = e.target.closest("[data-pick-person]");
    if (pickP) {
      e.preventDefault(); e.stopPropagation();
      const role = pickP.dataset.pickRole;
      const person = { id: +pickP.dataset.pickPerson, name: pickP.dataset.pickName, photo: pickP.dataset.pickPhoto || null };
      const targetHash = pickP.dataset.pickMedia === "tv" ? "#/series" : "#/";
      const key = role === "director" ? "directors" : "actors";
      S.filters[key] = (S.filters[key] || []).some(x => x.id === person.id)
        ? S.filters[key]
        : [...(S.filters[key] || []), person];
      store.set("filters", S.filters); S.results = null; S.tvResults = null; S.filtersOpen = true;
      closeModal(true);
      if ((location.hash.split("?")[0] || "#/") !== targetHash) {
        location.hash = targetHash;
      } else {
        history.replaceState(null, "", targetHash);
        renderDiscover(pickP.dataset.pickMedia === "tv" ? "tv" : "movie");
      }
      toast(`${role === "director" ? "🎬" : "🎭"} ${T().picked_toast(person.name)}`);
      return;
    }
    const seen = e.target.closest("[data-seen]");
    if (seen) {
      e.stopPropagation();
      const id = +seen.dataset.seen, media = seen.dataset.media;
      const card = seen.closest(".card");
      const undo = { label: "↶ " + T().undo, run: async () => {
        try {
          if (media === "tv") { S.tvProfile = await api("/api/tv/log", { method: "POST", body: JSON.stringify({ profile_id: S.tvProfileId || "me", tmdb_id: id, status: "remove" }) }); S.tvResults = null; }
          else if (S.profileId) { S.profile = await api("/api/movie/log", { method: "POST", body: JSON.stringify({ profile_id: S.profileId, tmdb_id: id, status: "remove" }) }); S.results = null; }
          else { S.hidden = store.get("hidden", []).filter(x => x !== id); store.set("hidden", S.hidden); }
          if (card) { card.style.opacity = 1; card.style.display = ""; } else recommend();
          toast("✓ " + T().undone);
        } catch (err) { toast(errMsg(err)); }
      } };
      const done = () => { if (card) { card.style.transition = ".3s"; card.style.opacity = 0; setTimeout(() => { card.style.display = "none"; }, 300); } else recommend(); toast("👁 " + T().saved, undo); };
      if (media === "tv") api("/api/tv/log", { method: "POST", body: JSON.stringify({ profile_id: S.tvProfileId || "me", tmdb_id: id, status: "watched" }) })
        .then(p => { S.tvProfile = p; S.tvProfileId = p.id; store.set("tvProfile", p.id); S.tvResults = null; done(); }).catch(err => toast(errMsg(err)));
      else if (S.profileId) api("/api/movie/log", { method: "POST", body: JSON.stringify({ profile_id: S.profileId, tmdb_id: id, status: "watched" }) })
        .then(p => { S.profile = p; S.results = null; done(); }).catch(err => toast(errMsg(err)));
      else { S.hidden = [...new Set([...store.get("hidden", []), id])]; store.set("hidden", S.hidden); done(); }
      return;
    }
    const hide = e.target.closest("[data-hide]");
    if (hide) {
      e.stopPropagation();
      const id = +hide.dataset.hide; S.hidden = [...new Set([...store.get("hidden", []), id])]; store.set("hidden", S.hidden);
      const card = hide.closest(".card"); if (card) { card.style.transition = ".3s"; card.style.opacity = 0; card.style.transform = "scale(.9)"; setTimeout(() => card.remove(), 300); }
      else recommend();
      toast("✓ " + T().hide); return;
    }
    const open = e.target.closest("[data-open]");
    if (open) return openMovie(open.dataset.open, !!open.dataset.trailer, open.dataset.media || "movie");
    const card = e.target.closest(".card[data-id]");
    if (card && card.dataset.id !== "null") {
      const media = card.dataset.media || "movie";
      if ($("#modal").classList.contains("open")) {
        history.replaceState(null, "", location.hash.split("?")[0] + `?${media === "tv" ? "tv" : "movie"}=` + card.dataset.id);
        $("#modalBody").parentElement.scrollTop = 0; return openMovie(card.dataset.id, false, media);
      }
      return openMovie(card.dataset.id, false, media);
    }
    if (e.target.closest("[data-close]")) closeModal();
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape") closeModal(); });
  // broken poster -> ask the server for a fresh TMDB poster -> else show the title
  document.addEventListener("error", e => {
    const img = e.target;
    if (!(img instanceof HTMLImageElement) || !img.dataset.fallback) return;
    if (!img.dataset.tried && !img.src.includes("/api/poster/")) { img.dataset.tried = "1"; img.src = img.dataset.fallback; return; }
    const d = document.createElement("div"); d.className = "noimg"; d.textContent = img.dataset.title || ""; img.replaceWith(d);
  }, true);
  const hasModalParam = () => /[?&](movie|tv)=/.test(location.hash);
  window.addEventListener("hashchange", () => { if (!hasModalParam()) route(); });
  window.addEventListener("popstate", () => { if (!hasModalParam()) closeModal(true); });
  $("#langToggle").onclick = e => {
    const b = e.target.closest("button"); if (!b || b.dataset.lang === S.lang) return;
    S.lang = window.APP_LANG = b.dataset.lang; store.set("lang", S.lang); S.results = null; S.tvResults = null; route();
  };
  $("#region").onchange = e => { S.region = e.target.value; store.set("region", S.region); S.filters.providers = []; store.set("filters", S.filters); S.results = null; S.tvResults = null; route(); };

  // ------------------------------------------------------------------ boot
  (async () => {
    renderShell();
    try { S.health = await api("/api/health"); } catch {}
    if (S.health?.auth && !store.get("key", "")) { showLogin(); return; }
    if (S.profileId) { try { S.profile = await api(`/api/profile/${S.profileId}`); } catch { S.profileId = null; store.set("profile", null); } }
    if (S.tvProfileId) { try { S.tvProfile = await api(`/api/tv/profile/${S.tvProfileId}`); } catch { S.tvProfileId = null; store.set("tvProfile", null); } }
    route();
    if (S.profile?.username) syncLetterboxd(false);
    if (S.useWeather) loadWeather().then(w => {
      const chip = $("#wChip"); if (chip) { chip.outerHTML = weatherChip(); bindWeatherChip(); }
      if (w && $("#results")) { S.results = null; S.tvResults = null; recommend(); }   // re-rank with the weather
    });
    if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
  })();
})();
