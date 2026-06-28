// main.js — shared small behaviors across pages

document.addEventListener("DOMContentLoaded", () => {
  // Highlight the active nav link based on current path
  const links = document.querySelectorAll(".nav-link-custom");
  const path = window.location.pathname;
  links.forEach((link) => {
    try {
      const linkPath = new URL(link.href).pathname;
      if (linkPath === path) {
        link.classList.add("active");
      }
    } catch (e) {
      /* ignore malformed hrefs (e.g. anchors) */
    }
  });

  // Auto-dismiss flash alerts after a few seconds
  document.querySelectorAll(".alert").forEach((alert) => {
    setTimeout(() => {
      alert.style.transition = "opacity 0.4s ease";
      alert.style.opacity = "0";
      setTimeout(() => alert.remove(), 400);
    }, 5000);
  });
});
