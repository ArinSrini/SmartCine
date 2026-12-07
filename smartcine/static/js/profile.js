// Per-browser identity + API helper shared by the chat and movie pages.
// Also keeps a copy of this visitor's profile (likes, My List, learned channel weights) in
// localStorage and restores it when the server has restarted with an empty disk (free hosts).
const KEY = "sc_profile_v1";

export const USER = (() => {   // per-browser id; works when embedded (third-party cookies are blocked)
  try {
    let u = localStorage.getItem("sc_user");
    if (!u) { u = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/-/g, ""); localStorage.setItem("sc_user", u); }
    return u;
  } catch { return ""; }
})();

const headers = () => ({ "Content-Type": "application/json", ...(USER ? { "X-User": USER } : {}) });

async function raw(url, opts = {}) {
  const r = await fetch(url, { ...opts, headers: headers() });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// Hand the saved profile back once per page load; other calls wait for it (it is quick).
const restored = (async () => {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved) await raw("/api/profile/restore", { method: "POST", body: saved });
  } catch { /* nothing saved, storage blocked, or server busy: carry on */ }
})();

let saveTimer = null;
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    try { localStorage.setItem(KEY, JSON.stringify(await raw("/api/profile/export"))); } catch { /* ignore */ }
  }, 800);
}

const CHANGES = ["/api/feedback", "/api/chat", "/api/reset"];

export async function api(url, opts = {}) {
  await restored;
  const j = await raw(url, opts);
  if (CHANGES.some(p => url.startsWith(p))) saveSoon();
  return j;
}
