// Light / dark toggle shared by the chat and lab pages.
// No stored choice -> follow the OS; a click stores an explicit choice in localStorage.
const media = matchMedia("(prefers-color-scheme: dark)");
const root = document.documentElement;

export const currentTheme = () => root.dataset.theme || (media.matches ? "dark" : "light");

export function setTheme(theme) {
  root.classList.add("theme-anim");
  root.dataset.theme = theme;
  try { localStorage.setItem("sc_theme", theme); } catch { /* private mode */ }
  setTimeout(() => root.classList.remove("theme-anim"), 300);
}

export function initTheme(button) {
  if (!button) return;
  const label = () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    button.title = button.ariaLabel = `Switch to ${next} mode`;
  };
  label();
  button.addEventListener("click", () => { setTheme(currentTheme() === "dark" ? "light" : "dark"); label(); });
  media.addEventListener("change", label);
}
