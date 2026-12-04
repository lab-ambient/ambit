const toggles = [...document.querySelectorAll("[data-input]")];
for (const button of toggles) {
  button.addEventListener("click", () => {
    const present = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(present));
    button.textContent = present ? "Present" : "Missing";
    button.setAttribute(
      "aria-label",
      `Input ${button.dataset.input.toUpperCase()} ${present ? "present" : "missing"}`,
    );
    button.closest(".signal-row").classList.toggle("is-missing", !present);
    const mask = toggles.map(
      (item) => item.getAttribute("aria-pressed") === "true",
    );
    const valid = mask.some(Boolean);
    document.getElementById("mask-code").textContent = `[${mask.join(", ")}]`;
    document.getElementById("demo-status").textContent = valid
      ? "valid"
      : "unavailable";
    document.getElementById("demo-valid").textContent = `valid: ${valid}`;
    document.querySelector(".contract-demo").dataset.empty = String(!valid);
  });
}
const tabs = [...document.querySelectorAll("[data-tab]")];
const notes = {
  cli: "Native execution; build the Runtime first.",
  cpp: "Link against Ambit and its native dependencies. See the deployment guide.",
  http: "Loopback development service. Authentication and TLS are not included.",
};
function selectTab(button) {
  for (const tab of tabs) {
    const selected = tab === button;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden =
      !selected;
  }
  document.getElementById("interface-note").textContent =
    notes[button.dataset.tab];
  document.getElementById("copy-status").textContent = "";
}
for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    let next;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    if (event.key === "ArrowLeft")
      next = (index + tabs.length - 1) % tabs.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = tabs.length - 1;
    if (next !== undefined) {
      event.preventDefault();
      selectTab(tabs[next]);
      tabs[next].focus();
    }
  });
}
document.getElementById("copy-command")?.addEventListener("click", async () => {
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(
      document.querySelector("[role=tabpanel]:not([hidden]) code").textContent,
    );
    status.textContent = "Code copied.";
  } catch {
    status.textContent = "Select the code above and copy it manually.";
  }
});
const figure = document.querySelector(".flow-figure");
if (figure) {
  const control = figure.querySelector(".motion-toggle");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = false;
  let visible = true;
  const sync = () => {
    figure.dataset.motion =
      paused || !visible || document.hidden || reduced.matches
        ? "paused"
        : "running";
    control.textContent = reduced.matches
      ? "Reduced motion"
      : paused
        ? "Resume signals"
        : "Pause signals";
    control.setAttribute("aria-pressed", String(paused || reduced.matches));
    control.disabled = reduced.matches;
  };
  control.addEventListener("click", () => {
    paused = !paused;
    sync();
  });
  reduced.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
  new IntersectionObserver(
    (entries) => {
      visible = entries[0].isIntersecting;
      sync();
    },
    { threshold: 0 },
  ).observe(figure);
  sync();
}
