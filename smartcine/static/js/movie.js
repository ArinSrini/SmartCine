// SmartCine movie page
const $ = (s, el = document) => el.querySelector(s);
const esc = (s = "") => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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
  play: '<svg class="i" viewBox="0 0 24 24"><path d="M7 4v16l13-8z"/></svg>',
  plus: '<svg class="i" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
  check: '<svg class="i" viewBox="0 0 24 24"><path d="M5 12l5 5L20 7"/></svg>',
  up: '<svg class="i" viewBox="0 0 24 24"><path d="M7 10v10H4V10zM7 10l4-7c1.5 0 2.5 1 2.2 2.6L12.5 9H19a2 2 0 0 1 2 2.3l-1.3 7A2 2 0 0 1 17.7 20H7"/></svg>',
  down: '<svg class="i" viewBox="0 0 24 24"><path d="M17 14V4h3v10zM17 14l-4 7c-1.5 0-2.5-1-2.2-2.6l.7-3.4H5a2 2 0 0 1-2-2.3l1.3-7A2 2 0 0 1 6.3 4H17"/></svg>',
  imdb: '<svg class="i" viewBox="0 0 24 24"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>',
  star: '<svg class="i" viewBox="0 0 24 24"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z"/></svg>',
};
const CH = { ease: "EASE collaborative", svd: "PureSVD / CB2CF", semantic: "Taste embedding", query: "Your words", plot: "Synopsis match", lexical: "Cast · crew · keywords", tmdb: "TMDB crowd", quality: "Quality prior", explore: "Serendipity" };
const SHADES = ["var(--text)", "var(--text-2)", "var(--muted)", "var(--faint)", "var(--line-2)", "var(--line-2)", "var(--line)", "var(--line)", "var(--line)"];
const mid = +document.body.dataset.mid;
const money = n => (n ? "$" + n.toLocaleString("en-US") : "–");
const hm = m => (m ? `${Math.floor(m / 60)}h ${m % 60}m` : "");
const fmtDate = d => (d ? new Date(d + "T00:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }) : "–");
let state = {};

function toast(msg) {
  let t = $(".toast"); if (!t) { t = document.createElement("div"); t.className = "toast"; document.body.appendChild(t); }
  t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 2000);
}

async function main() {
  const from = sessionStorage.getItem("sc_from");
  if (from) $("#back").href = from;
  $("#back").addEventListener("click", e => { if (history.length > 1 && document.referrer.startsWith(location.origin)) { e.preventDefault(); history.back(); } });
  let m;
  try { m = await api(`/api/movie/${mid}`); }
  catch (e) { $("#movie").innerHTML = `<section class="msec" style="padding-top:120px"><h2>Couldn't load this movie</h2><p class="muted">${esc(e.message)}</p></section>`; return; }
  const card = JSON.parse(sessionStorage.getItem("sc_card_" + mid) || "null");
  state = { like: m.state.liked, dislike: m.state.disliked, list: m.state.listed };
  document.title = `${m.title} (${m.year || ""}) · SmartCine`;
  $("#askAbout").href = `/?q=${encodeURIComponent("More like " + m.title)}`;
  const ends = m.runtime ? new Date(Date.now() + m.runtime * 60000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : "";
  const trailer = m.videos?.[0]?.key || m.trailer;
  const facts = [
    ["Runtime", m.runtime ? `${hm(m.runtime)} <span class="muted">· Ends ${ends}</span>` : "–"],
    ["Language", esc(m.language || "–") + (m.spoken?.length > 1 ? ` <span class="muted">+${m.spoken.length - 1}</span>` : "")],
    ["Release date", fmtDate(m.release_date)],
    ...(m.status && m.status !== "Released" ? [["Status", esc(m.status)]] : []),
    ["Budget", money(m.budget)],
    ["Revenue", money(m.revenue)],
  ];
  const reasons = card?.reasons || [];
  const ch = card?.channels || m.why;
  $("#movie").innerHTML = `
    <section class="mhero">
      <div class="bg" style="background-image:url('${m.backdrop || m.poster || ""}')"></div>
      <div>
        ${m.logo ? `<img class="mlogo" src="${m.logo}" alt="${esc(m.title)}">` : `<h1 class="mtitle">${esc(m.title)}</h1>`}
        <div class="genres">${(m.genres || []).map(esc).join("<i></i>")}</div>
        <div class="mactions">
          ${trailer ? `<button class="play" data-video="${trailer}">${I.play}Trailer</button>` : ""}
          <button class="round" data-fb="list" title="My List">${state.list ? I.check : I.plus}</button>
          <button class="round" data-fb="like" title="I like this">${I.up}</button>
          <button class="round" data-fb="dislike" title="Not for me">${I.down}</button>
          ${m.imdb_id ? `<a class="round" href="https://www.imdb.com/title/${m.imdb_id}/" target="_blank" rel="noopener" title="Open on IMDb">${I.imdb}</a>` : ""}
        </div>
        <div class="mmeta">
          ${m.year ? `<span>${m.year}</span>` : ""}${m.runtime ? `<span>${hm(m.runtime)}</span>` : ""}
          ${m.certification ? `<span class="badge">${esc(m.certification)}</span>` : ""}
          ${m.vote_count ? `<span class="star">${I.star}${m.vote_average.toFixed(1)} <span class="muted" style="font-weight:400">(${m.vote_count.toLocaleString()})</span></span>` : ""}
        </div>
        ${m.directors?.length ? `<div class="crew-line"><span>Director:</span> ${esc(m.directors.join(", "))}</div>` : ""}
        ${m.tagline ? `<p class="tagline">${esc(m.tagline)}</p>` : ""}
        <p class="plot" id="plot">${esc(m.overview || "")}</p>
        ${(m.overview || "").length > 240 ? `<button class="readmore" id="more">Read more</button>` : ""}
      </div>
      <aside>
        <dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
        ${m.companies?.length ? `<div class="studios">${m.companies.map(c => c.logo ? `<img src="${c.logo}" alt="${esc(c.name)}" title="${esc(c.name)}">` : `<span>${esc(c.name)}</span>`).join("")}</div>` : ""}
      </aside>
    </section>
    ${watchHTML(m)}
    ${reasons.length || ch ? whyHTML(reasons, ch) : ""}
    ${m.cast?.length ? `<section class="msec"><h2>Cast</h2><div class="cast">${m.cast.map(c => `<figure>${c.profile ? `<img src="${c.profile}" alt="" loading="lazy">` : '<div class="ph"></div>'}<b>${esc(c.name)}</b><small>${esc(c.character || "")}</small></figure>`).join("")}</div></section>` : ""}
    ${m.videos?.length ? `<section class="msec"><h2>Trailers</h2><div class="trailers">${m.videos.slice(0, 6).map(v => `<button class="trailer" data-video="${v.key}"><img src="https://i.ytimg.com/vi/${v.key}/hqdefault.jpg" alt="" loading="lazy"><span class="pbtn">${I.play}</span><span class="cap"><b>${esc(v.name)}</b><small>${esc(v.type)}</small></span></button>`).join("")}</div></section>` : ""}
    <section class="msec"><h2>More like this</h2><div class="more-grid" id="moreGrid">${'<div><div class="skel" style="aspect-ratio:2/3;height:auto"></div></div>'.repeat(6)}</div></section>
    <footer class="mfoot">Data and images from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability for India via JustWatch.</footer>`;
  paintFb();
  api(`/api/movie/${mid}/more`).then(r => {
    r.items.forEach(x => sessionStorage.setItem("sc_card_" + x.id, JSON.stringify(x)));
    $("#moreGrid").innerHTML = r.items.map(x => `<a class="mcard" href="/movie/${x.id}"><img src="${x.poster || ""}" alt="" loading="lazy"><b>${esc(x.title)}</b><small>${[x.year, x.vote_count ? "★ " + x.vote_average.toFixed(1) : ""].filter(Boolean).join(" · ")}</small></a>`).join("") || '<p class="muted">Nothing similar found yet.</p>';
  }).catch(() => ($("#moreGrid").innerHTML = ""));
}

function watchHTML(m) {
  const w = m.watch || {};
  const groups = [["Stream", [...(w.flatrate || []), ...(w.free || []), ...(w.ads || [])]], ["Rent", w.rent || []], ["Buy", w.buy || []]].filter(([, a]) => a.length);
  const body = groups.length
    ? groups.map(([k, arr]) => `<div class="watch-row"><b>${k}</b>${arr.map(p => `<a class="prov" ${w.link ? `href="${w.link}" target="_blank" rel="noopener"` : ""}><img src="${p.logo}" alt="">${esc(p.name)}</a>`).join("")}</div>`).join("")
    : `<p class="muted">Not available to stream in India right now${m.release_date > new Date().toISOString().slice(0, 10) ? ". Releases " + fmtDate(m.release_date) : ""}.</p>`;
  return `<section class="msec"><h2>Where to watch</h2><div class="watch">${body}</div></section>`;
}

function whyHTML(reasons, ch) {
  const entries = ch ? Object.entries(ch).sort((a, b) => b[1] - a[1]) : [];
  return `<section class="msec"><h2>Why SmartCine recommended this</h2><div class="why-panel">
    <div class="reasons">${reasons.map(r => `<span class="reason">${esc(r.text)}</span>`).join("") || '<span class="reason">Surfaced by the hybrid ranker</span>'}</div>
    ${entries.length ? `<div class="chanbar">${entries.map(([k, v], i) => `<span title="${CH[k] || k}" style="width:${v * 100}%;background:${SHADES[i]}"></span>`).join("")}</div>
    <div class="legend">${entries.map(([k, v], i) => `<span><i style="background:${SHADES[i]}"></i>${CH[k] || k} ${(v * 100).toFixed(0)}%</span>`).join("")}</div>` : ""}
  </div></section>`;
}

function paintFb() {
  document.querySelectorAll("[data-fb]").forEach(b => {
    const k = b.dataset.fb;
    b.classList.toggle("on", !!state[k]);
    if (k === "list") b.innerHTML = state.list ? I.check : I.plus;
  });
}

async function feedback(kind) {
  const action = state[kind] ? "un" + kind : kind;
  state[kind] = !state[kind];
  if (kind === "like" && state.like) state.dislike = false;
  if (kind === "dislike" && state.dislike) state.like = false;
  paintFb();
  await api("/api/feedback", { method: "POST", body: JSON.stringify({ movie_id: mid, action }) });
  toast({ like: "Liked. Future picks will lean this way", dislike: "Got it, fewer like this", list: "Saved to My List", unlist: "Removed from My List", unlike: "Like removed", undislike: "Removed" }[action]);
}

function playVideo(key) {
  const d = document.createElement("div");
  d.className = "video-modal";
  d.innerHTML = `<div class="frame"><button class="x">Close ✕</button><iframe src="https://www.youtube-nocookie.com/embed/${key}?autoplay=1&rel=0" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen></iframe></div>`;
  d.addEventListener("click", e => { if (e.target === d || e.target.closest(".x")) d.remove(); });
  document.body.appendChild(d);
}

document.addEventListener("click", e => {
  const v = e.target.closest("[data-video]"); if (v) { playVideo(v.dataset.video); return; }
  const f = e.target.closest("[data-fb]"); if (f) { feedback(f.dataset.fb); return; }
  if (e.target.closest("#more")) { $("#plot").classList.toggle("open"); e.target.textContent = $("#plot").classList.contains("open") ? "Show less" : "Read more"; }
});
document.addEventListener("keydown", e => { if (e.key === "Escape") document.querySelector(".video-modal")?.remove(); });
window.addEventListener("scroll", () => $("#mtop").classList.toggle("solid", scrollY > 60), { passive: true });
main();
