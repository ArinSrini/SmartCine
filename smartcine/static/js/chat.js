// SmartCine chat (Perplexity-style threads). Vanilla ES module, no build step.
import { initTheme, localizeShortcuts } from "./theme.js";
const $ = (s, el = document) => el.querySelector(s);
const esc = (s = "") => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const md = s => esc(s).split(/\n{2,}/).map(p => `<p>${p.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*(.+?)\*/g, "<i>$1</i>")}</p>`).join("");
const USER = (() => {   // per-browser id; works when embedded (third-party cookies are blocked)
  try {
    let u = localStorage.getItem("sc_user");
    if (!u) { u = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/-/g, ""); localStorage.setItem("sc_user", u); }
    return u;
  } catch { return ""; }
})();
const api = async (url, opts = {}) => {
  const r = await fetch(url, { ...opts, headers: { "Content-Type": "application/json", ...(USER ? { "X-User": USER } : {}) } });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
const I = {
  arrow: '<svg class="i" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>',
  plus: '<svg class="i" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
  spark: '<svg class="i" viewBox="0 0 24 24"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/></svg>',
  copy: '<svg class="i" viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg>',
  redo: '<svg class="i" viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-3-6.7L21 8M21 3v5h-5"/></svg>',
  list: '<svg class="i" viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h10"/></svg>',
  answer: '<svg class="i" viewBox="0 0 24 24"><path d="M4 5h16v11H8l-4 4z"/></svg>',
  related: '<svg class="i" viewBox="0 0 24 24"><path d="M4 6h10M4 12h16M4 18h12"/></svg>',
  film: '<svg class="i" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 5v14M17 5v14M3 9h4M3 15h4M17 9h4M17 15h4"/></svg>',
};
const STARTERS = ["Tamil thrillers with Vijay Sethupathi", "Feel-good Malayalam movies rated 7+", "Something like Interstellar but under 2 hours",
  "90s Hindi romantic movies", "Upcoming Telugu action", "Mind-bending Korean films", "Hidden gems from the last 5 years", "Lokesh Kanagaraj movies"];
const STEPS = ["Understanding your request", "Searching TMDB and the catalogue", "Ranking with the hybrid model", "Diversifying and explaining picks"];

// ---------------------------------------------------------------- thread storage
const load = () => { try { return JSON.parse(localStorage.getItem("sc_threads") || "[]"); } catch { return []; } };
const save = ts => { try { localStorage.setItem("sc_threads", JSON.stringify(ts.slice(0, 40))); } catch { /* quota */ } };
let threads = load();
let current = null;
const findThread = id => threads.find(t => t.id === id);

function renderHistory() {
  $("#history").innerHTML = threads.map(t => `<a href="/?t=${t.id}" data-thread="${t.id}" class="${current && current.id === t.id ? "on" : ""}">${esc(t.title)}</a>`).join("")
    || '<span class="muted" style="font-size:13px;padding:6px 10px">No threads yet</span>';
}

// ---------------------------------------------------------------- views
function showHome() {
  current = null;
  $("#home").hidden = false; $("#thread").hidden = true; $("#followup").hidden = true;
  $("#starters").innerHTML = [...STARTERS].sort(() => Math.random() - .5).slice(0, 5).map(s => `<button type="button">${esc(s)}</button>`).join("");
  renderHistory();
  setTimeout(() => $("#homeInput").focus(), 50);
}

function showThread(t) {
  current = t;
  $("#home").hidden = true; $("#thread").hidden = false; $("#followup").hidden = false;
  $("#thread").innerHTML = t.turns.map((turn, i) => turnHTML(turn, i === t.turns.length - 1)).join("");
  document.title = `${t.title} · SmartCine`;
  renderHistory();
}

const year = m => m.year || (m.release_date || "").slice(0, 4);
const rating = m => (m.vote_count > 0 && m.vote_average ? `★ ${m.vote_average.toFixed(1)}` : "");
const rt = m => (m.runtime ? `${Math.floor(m.runtime / 60)}h ${m.runtime % 60}m` : "");

function turnHTML(turn, last) {
  const r = turn.res;
  if (!r) return `<article class="turn"><h2 class="q">${esc(turn.q)}</h2>${loadingHTML()}</article>`;
  if (r.error) return `<article class="turn"><h2 class="q">${esc(turn.q)}</h2><div class="answer"><p>Something went wrong: ${esc(r.error)}</p></div></article>`;
  const items = r.items || [];
  const strip = items.length ? `<div class="poster-strip">${items.slice(0, 4).map(m => `<a href="/movie/${m.id}" data-movie="${m.id}"><img src="${m.poster || ""}" alt="" loading="lazy"><span>${esc(m.title)}</span></a>`).join("")}</div>` : "";
  const chips = r.understood?.length ? `<div class="label">${I.spark}Understood</div><div class="chips">${r.understood.map(c => `<span class="chip">${esc(c)}</span>`).join("")}</div>` : "";
  const list = items.length ? `<div class="label">${I.film}Picks <span class="count">${items.length}</span></div><div class="results">${items.map((m, i) => `
      <a class="res" href="/movie/${m.id}" data-movie="${m.id}">
        <img src="${m.poster || ""}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
        <div>
          <h3>${esc(m.title)} <span>${year(m)}</span></h3>
          <div class="meta">${[m.language, (m.genres || []).slice(0, 3).join(", "), rating(m), rt(m)].filter(Boolean).map(esc).join(" · ")}</div>
          ${m.reasons?.[0] ? `<div class="why">${I.spark}${esc(m.reasons.map(x => x.text).slice(0, 2).join(" · "))}</div>` : ""}
          <div class="ov">${esc(m.overview || "")}</div>
        </div>
        <span class="go">${I.arrow}</span>
      </a>`).join("")}</div>` : "";
  const d = r.debug || {};
  const toolbar = `<div class="toolbar"><button class="tb" data-copy>${I.copy}Copy</button><button class="tb" data-redo="${esc(turn.q)}">${I.redo}Rewrite</button>
      ${d.ms != null ? `<span class="stat">${d.candidates || 0} candidates · ${Object.keys(d.channels || {}).length} signals fused · ${((d.ms + (d.parse_ms || 0)) / 1000).toFixed(1)}s</span>` : ""}</div>`;
  const related = last && r.related?.length ? `<div class="label">${I.related}Related</div><div class="related">${r.related.map(q => `<a data-ask="${esc(q)}">${esc(q)}${I.plus}</a>`).join("")}</div>` : "";
  return `<article class="turn"><h2 class="q">${esc(turn.q)}</h2>${strip}${chips}
    <div class="label">${I.answer}Answer</div><div class="answer">${md(r.answer || "")}</div>${list}${toolbar}${related}</article>`;
}

function loadingHTML() {
  return `<div class="label">${I.spark}Working</div><div class="steps">${STEPS.map((s, i) => `<div class="step ${i === 0 ? "on" : ""}" data-step="${i}"><span class="dot"></span>${s}</div>`).join("")}</div>
    <div class="skel" style="width:92%;margin-top:22px"></div><div class="skel" style="width:78%"></div><div class="skel" style="width:85%"></div>`;
}

function animateSteps(el) {
  let i = 0;
  const tick = () => {
    const steps = el.querySelectorAll(".step");
    if (!steps.length) return;
    steps[i]?.classList.add("done");
    i = Math.min(i + 1, steps.length - 1);
    steps[i]?.classList.add("on");
  };
  const ids = [setTimeout(tick, 700), setTimeout(tick, 1900), setTimeout(tick, 3600)];
  return () => ids.forEach(clearTimeout);
}

// ---------------------------------------------------------------- ask
async function ask(q) {
  q = q.trim();
  if (!q) return;
  if (!current) {
    current = { id: Math.random().toString(36).slice(2, 10), title: q.slice(0, 60), ts: Date.now(), state: {}, turns: [] };
    threads.unshift(current);
    history.pushState({ t: current.id }, "", `/?t=${current.id}`);
  }
  const t = current;
  const turn = { q, res: null };
  t.turns.push(turn);
  showThread(t);
  const el = $("#thread").lastElementChild;
  el.scrollIntoView({ behavior: "smooth", block: "start" });
  const stop = animateSteps(el);
  try {
    turn.res = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: q, state: t.state, diversity: +$("#diversity").value, rerank: $("#rerank").value }) });
    t.state = turn.res.state || {};
  } catch (e) {
    turn.res = { error: e.message };
  }
  stop();
  delete turn.res?.state;
  save(threads);
  if (current === t) {
    showThread(t);
    $("#thread").lastElementChild.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

// ---------------------------------------------------------------- my list
async function showMyList() {
  current = null;
  $("#home").hidden = true; $("#followup").hidden = true;
  const th = $("#thread"); th.hidden = false;
  th.innerHTML = `<article class="turn"><h2 class="q">My List</h2><div class="skel"></div></article>`;
  const p = await api("/api/profile");
  const listed = p.feedback.filter(f => f.kind === "list" && f.movie).map(f => f.movie).reverse();
  const liked = p.feedback.filter(f => f.kind === "like" && f.movie).map(f => f.movie).reverse();
  const block = (title, arr) => arr.length ? `<div class="label">${I.film}${title} <span class="count">${arr.length}</span></div><div class="results">${arr.map(m => `
      <a class="res" href="/movie/${m.id}"><img src="${m.poster || ""}" alt=""><div><h3>${esc(m.title)} <span>${year(m)}</span></h3>
      <div class="meta">${[m.language, (m.genres || []).slice(0, 3).join(", "), rating(m)].filter(Boolean).map(esc).join(" · ")}</div>
      <div class="ov">${esc(m.overview || "")}</div></div><span class="go">${I.arrow}</span></a>`).join("")}</div>` : "";
  th.innerHTML = `<article class="turn"><h2 class="q">My List</h2>${block("Saved", listed)}${block("Liked", liked)}
    ${!listed.length && !liked.length ? '<div class="answer"><p class="muted">Nothing saved yet. Open any movie and use + to save it, or 👍 to teach SmartCine your taste.</p></div>' : ""}</article>`;
}

// ---------------------------------------------------------------- events
function wireComposer(form, input, btn) {
  const fit = () => {
    input.style.height = "auto";
    const h = input.scrollHeight;
    input.style.height = Math.min(h, 200) + "px";
    input.style.overflowY = h > 200 ? "auto" : "hidden";   // scrollbar only when really needed
    btn.disabled = !input.value.trim();
  };
  input.addEventListener("input", fit);
  input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
  form.addEventListener("submit", e => { e.preventDefault(); const v = input.value; input.value = ""; fit(); ask(v); });
}
wireComposer($("#homeForm"), $("#homeInput"), $("#homeSend"));
wireComposer($("#followForm"), $("#followInput"), $("#followSend"));

document.addEventListener("click", e => {
  const t = e.target;
  const s = t.closest(".starters button"); if (s) { ask(s.textContent); return; }
  const a = t.closest("[data-ask]"); if (a) { ask(a.dataset.ask); return; }
  const r = t.closest("[data-redo]"); if (r) { ask(r.dataset.redo); return; }
  const c = t.closest("[data-copy]");
  if (c) { navigator.clipboard?.writeText(c.closest(".turn").querySelector(".answer").innerText); c.lastChild.textContent = "Copied"; return; }
  const m = t.closest("[data-movie]");
  if (m && current) {
    const turn = current.turns.find(x => x.res?.items?.some(i => i.id === +m.dataset.movie));
    const card = turn?.res.items.find(i => i.id === +m.dataset.movie);
    if (card) sessionStorage.setItem("sc_card_" + card.id, JSON.stringify(card));
    sessionStorage.setItem("sc_from", location.pathname + location.search);
    return;
  }
  const h = t.closest("[data-thread]");
  if (h) { e.preventDefault(); const th = findThread(h.dataset.thread); if (th) { history.pushState({ t: th.id }, "", `/?t=${th.id}`); showThread(th); } $("#side").classList.remove("open"); return; }
  if (t.closest("#newThread")) { e.preventDefault(); history.pushState({}, "", "/"); showHome(); return; }
  if (t.closest("#myListBtn")) { e.preventDefault(); showMyList(); return; }
  if (t.closest("#menuBtn")) { $("#side").classList.toggle("open"); return; }
  if (!t.closest("#side")) $("#side").classList.remove("open");
});
initTheme(document.querySelector("#themeBtn"));
localizeShortcuts();

// ---------------------------------------------------------------- about popup
const about = $("#about");
$("#infoBtn").onclick = () => about.showModal();
$("#aboutClose").onclick = () => about.close();
about.addEventListener("click", e => { if (e.target === about) about.close(); });   // click on backdrop
about.querySelectorAll(".about-try button").forEach(b => b.addEventListener("click", () => { about.close(); ask(b.textContent); }));

$("#resetBtn").onclick = async () => {
  if (!confirm("Reset your taste profile (likes, list and learned weights)?")) return;
  await api("/api/reset", { method: "POST", body: "{}" });
  localStorage.removeItem("sc_threads"); threads = [];
  history.pushState({}, "", "/"); showHome();
};
document.addEventListener("keydown", e => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); history.pushState({}, "", "/"); showHome(); } });
window.addEventListener("popstate", route);

function route() {
  const id = new URLSearchParams(location.search).get("t");
  const t = id && findThread(id);
  t ? showThread(t) : showHome();
  const q = new URLSearchParams(location.search).get("q");
  if (q && !t) ask(q);
}
route();
