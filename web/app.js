// Florify UI: one form, one API call, then the bouquet. No framework, no build step.

const EXAMPLES = [
  "I really appreciate everything she has done for me, and I want to show her how much I care without being too romantic.",
  "I'm sad that she lost someone, and I want to comfort her.",
  "Congratulations on your promotion, I am so proud of you!",
];

const COLORS = ["Red", "Pink", "White", "Yellow", "Orange", "Purple", "Blue", "Lavender", "Coral", "Peach"];

// Swatch colors for flowers without a reviewed photo.
const SWATCH = {
  Red: "#C8312F", "Dark Red": "#7E1F24", Pink: "#F2A7B8", White: "#F7F4EE", Yellow: "#F4D35E",
  Orange: "#F08A3C", Purple: "#7B4B94", Blue: "#5B7DB1", Lavender: "#B9A3D6", Coral: "#F27B6B",
  Peach: "#F7C3A1", Magenta: "#C2347C", Bronze: "#A8683A", Burgundy: "#6E1E31",
  Variegated: "linear-gradient(135deg, #F7F4EE 0 33%, #C8312F 33% 66%, #F7F4EE 66%)",
  "Red and White": "linear-gradient(135deg, #C8312F 0 50%, #F7F4EE 50%)",
  Mixed: "linear-gradient(135deg, #F4D35E, #F2A7B8, #7B4B94)", Any: "#CFE3D4",
};
const DARK_SWATCHES = new Set(["Red", "Dark Red", "Purple", "Blue", "Magenta", "Bronze", "Burgundy"]);

const SOURCE_NAMES = {
  greenaway_1884: "Greenaway (1884)", dumont_1852: "Dumont (1852)", hooper_1845: "Hooper (1845)",
  ward_lock_1877: "Ward, Lock and Tyler (1877)", turner_1884: "Turner (1884)", iastate: "Iowa State Extension",
  almanac: "Old Farmer's Almanac", clemson: "Clemson HGIC", saf: "Society of American Florists",
  illinois: "Illinois Extension", missouri: "University of Missouri", rhs: "Royal Horticultural Society",
  bfa: "British Florist Association",
};

const $ = (selector) => document.querySelector(selector);
const form = $("#bouquet-form");
const message = $("#message");
const statusBox = $("#status");
const result = $("#result");
const submit = $("#submit");
let lastFlowers = [];

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function flowerLabel(flower) {
  return flower.color === "Any" ? flower.name : `${flower.color} ${flower.name.toLowerCase()}`;
}

function photoOrSwatch(flower, className, withLabel = true) {
  if (flower.image_url) {
    return `<img src="${escapeHtml(flower.image_url)}" alt="${escapeHtml(flowerLabel(flower))}" loading="lazy" class="${className || ""}">`;
  }
  const textColor = DARK_SWATCHES.has(flower.color) ? "#FFFFFF" : "#2B2420";
  const label = withLabel ? `${escapeHtml(flowerLabel(flower))}<span class="visually-hidden"> (no photo yet)</span>` : "";
  return `<div class="tag__swatch" style="background:${SWATCH[flower.color] || SWATCH.Any};color:${textColor}">${label}</div>`;
}

// Theme toggle, saved between visits.
const themeToggle = $("#theme-toggle");
function syncThemeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  themeToggle.setAttribute("aria-pressed", String(dark));
  themeToggle.querySelector(".theme-toggle__label").textContent = dark ? "Light mode" : "Dark mode";
}
themeToggle.addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  localStorage.setItem("florify-theme", dark ? "dark" : "light");
  syncThemeButton();
});
syncThemeButton();

// Example messages fill the box and focus it.
$("#examples .examples__list").innerHTML = EXAMPLES.map((text) =>
  `<li><button type="button" class="example-button">${escapeHtml(text)}</button></li>`).join("");
document.querySelectorAll(".example-button").forEach((button) => button.addEventListener("click", () => {
  message.value = button.textContent;
  updateCount();
  message.focus();
}));

$("#color-picks").innerHTML = COLORS.map((color) => `
  <div class="color-pick">
    <input type="checkbox" id="color-${color}" name="preferred_colors" value="${color}">
    <label for="color-${color}"><span class="swatch-dot" style="background:${SWATCH[color]}"></span>${color}</label>
  </div>`).join("");

function updateCount() {
  $("#message-count").textContent = `${message.value.length} / 1000`;
}
message.addEventListener("input", () => {
  updateCount();
  if (message.value.trim()) showFieldError("");
});

function showFieldError(text) {
  const error = $("#message-error");
  error.hidden = !text;
  error.textContent = text;
  message.setAttribute("aria-invalid", text ? "true" : "false");
}

function readRequest() {
  const data = { text: message.value.trim() };
  const occasion = $("#occasion").value;
  const relationship = $("#relationship").value;
  if (occasion) data.occasion = occasion;
  if (relationship) data.relationship = relationship;
  const stems = parseInt($("#stems").value, 10);
  if (!Number.isNaN(stems)) data.total_stems = stems;
  data.preferred_colors = [...document.querySelectorAll("input[name=preferred_colors]:checked")].map((box) => box.value);
  data.excluded_flowers = $("#exclude").value.split(",").map((name) => name.trim()).filter(Boolean);
  data.keep_message = $("#keep-message").checked;
  return data;
}

function showStatus(kind, title, body, items = []) {
  statusBox.hidden = false;
  statusBox.className = `status${kind === "error" ? " status--error" : ""}`;
  statusBox.setAttribute("role", kind === "error" ? "alert" : "status");
  const petals = kind === "loading" ? '<div class="petals" aria-hidden="true"><span></span><span></span><span></span></div>' : "";
  statusBox.innerHTML = `${petals}<p class="status__title">${escapeHtml(title)}</p><p>${escapeHtml(body)}</p>
    ${items.length ? `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : ""}`;
}

// Pydantic 422 errors arrive as a list; turn each into a sentence a person understands.
function validationMessages(detail) {
  const names = { text: "Message", total_stems: "Number of stems", occasion: "Occasion" };
  return detail.map((error) => {
    const field = names[error.loc?.[error.loc.length - 1]] || "A field";
    if (error.type === "greater_than") return `${field} must be larger than ${error.ctx?.gt}.`;
    if (error.type === "greater_than_equal") return `${field} must be at least ${error.ctx?.ge}.`;
    if (error.type === "less_than_equal") return `${field} must be at most ${error.ctx?.le}.`;
    if (error.type === "string_too_long") return `${field} is too long.`;
    return `${field}: ${error.msg}`;
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const request = readRequest();
  if (!request.text) {
    showFieldError("write a few words about what you want to say.");
    message.focus();
    return;
  }
  showFieldError("");
  submit.disabled = true;
  submit.textContent = "Arranging your bouquet";
  result.hidden = true;
  showStatus("loading", "Reading your message", "Finding the feeling, choosing flowers and counting stems. This takes a few seconds.");

  try {
    const response = await fetch("/v1/bouquets/generate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request),
    });
    const body = await response.json();
    if (response.ok && body.notice) {
      showNotice(body.notice);
    } else if (response.ok) {
      statusBox.hidden = true;
      renderResult(body);
    } else if (response.status === 422 && Array.isArray(body.detail)) {
      showStatus("error", "Something in the form needs a fix", "Change these and try again:", validationMessages(body.detail));
    } else if (response.status === 422) {
      showStatus("error", "No bouquet fits these limits",
        "Try fewer stems, fewer exclusions, or no color preference.", (body.warnings || []).filter((w) => !/price/i.test(w)));
    } else {
      showStatus("error", "The server had a problem", `It answered with status ${response.status}. Try again in a moment.`);
    }
  } catch {
    showStatus("error", "Florify is not reachable", "Check that the server is running, then try again.");
  } finally {
    submit.disabled = false;
    submit.textContent = "Make my bouquet";
  }
});

// A notice replaces the bouquet, for example when a message reads as anger.
function showNotice(notice) {
  const titles = { self_harm: "Before any flowers", harmful_message: "No bouquet for this one" };
  showStatus("notice", titles[notice.code] || "No bouquet for this one", notice.text);
  const example = notice.text.match(/"([^"]+)"/);
  if (example) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example-button status__action";
    button.textContent = `Use this instead: ${example[1]}`;
    button.addEventListener("click", () => {
      message.value = example[1];
      updateCount();
      statusBox.hidden = true;
      message.focus();
    });
    statusBox.appendChild(button);
  }
}

// Stem anchors (x, y) in a 400 x 440 frame, drawn back to front. The front paper hides the stem ends.
const SPOTS = [
  { x: 200, y: 200, tilt: 0, size: 42 },
  { x: 118, y: 236, tilt: -20, size: 38 },
  { x: 282, y: 236, tilt: 20, size: 38 },
  { x: 160, y: 254, tilt: -8, size: 40 },
  { x: 242, y: 254, tilt: 9, size: 40 },
  { x: 92, y: 282, tilt: -28, size: 32 },
  { x: 308, y: 282, tilt: 28, size: 32 },
  { x: 200, y: 280, tilt: 0, size: 38 },
  { x: 140, y: 300, tilt: -14, size: 31 },
  { x: 260, y: 300, tilt: 14, size: 31 },
];

// Spread stems so each flower appears in proportion to its quantity, colors interleaved.
function bloomOrder(flowers, slots = SPOTS.length) {
  const total = flowers.reduce((sum, f) => sum + f.quantity, 0);
  const counts = flowers.map((f) => Math.max(1, Math.round((f.quantity / total) * slots)));
  while (counts.reduce((a, b) => a + b, 0) > slots) counts[counts.indexOf(Math.max(...counts))] -= 1;
  const order = [];
  for (let round = 0; order.length < counts.reduce((a, b) => a + b, 0); round += 1) {
    flowers.forEach((flower, i) => { if (counts[i] > round) order.push(flower); });
  }
  return order;
}

const PAPER_DEFS = `
  <defs>
    <linearGradient id="paper-back" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" style="stop-color:var(--kraft-fold)"/><stop offset="1" style="stop-color:var(--kraft-back)"/>
    </linearGradient>
    <linearGradient id="paper-front" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" style="stop-color:var(--kraft-back)"/><stop offset="0.35" style="stop-color:var(--kraft)"/>
      <stop offset="0.55" style="stop-color:var(--kraft-fold)"/><stop offset="1" style="stop-color:var(--kraft-back)"/>
    </linearGradient>
    <linearGradient id="satin" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" style="stop-color:var(--accent)" stop-opacity="0.75"/><stop offset="0.45" style="stop-color:var(--accent)"/>
      <stop offset="1" style="stop-color:var(--accent)" stop-opacity="0.85"/>
    </linearGradient>
  </defs>`;

function renderBouquet(flowers) {
  const container = $("#fan");
  const withCutouts = flowers.filter((flower) => flower.cutout_url);
  if (!withCutouts.length) {
    container.hidden = true;
    return;
  }
  container.hidden = false;
  const stems = bloomOrder(withCutouts);
  const blooms = stems.map((flower, i) => {
    const spot = SPOTS[i];
    return `<img class="bouquet__bloom" src="${escapeHtml(flower.cutout_url)}" alt="" loading="lazy"
      style="left:${spot.x / 4}%;top:${(spot.y / 440) * 100}%;width:${spot.size}%;--tilt:${spot.tilt}deg;z-index:${2 + i};animation-delay:${120 + i * 80}ms">`;
  }).join("");
  container.innerHTML = `
    <svg class="bouquet__layer bouquet__back" viewBox="0 0 400 440" aria-hidden="true">${PAPER_DEFS}
      <path fill="url(#paper-back)" class="paper-edge" d="M156 430 L 44 196 C 62 120 128 74 200 66 C 272 74 338 120 356 196 L 244 430 Z"/>
      <path class="paper-crease" d="M200 66 L 200 260 M 90 150 L 170 300 M 310 150 L 230 300"/>
    </svg>
    ${blooms}
    <svg class="bouquet__layer bouquet__front" viewBox="0 0 400 440" aria-hidden="true">
      <path fill="url(#paper-front)" class="paper-edge" d="M92 286 C 150 306 250 306 308 286 L 240 432 L 160 432 Z"/>
      <path class="paper-turn" d="M92 286 C 150 306 250 306 308 286 L 302 300 C 248 320 152 320 98 300 Z"/>
      <path class="paper-crease" d="M140 306 L 176 432 M 262 306 L 226 432"/>
      <path fill="url(#satin)" d="M170 372 C 190 379 210 379 230 372 L 228 386 C 210 393 190 393 172 386 Z"/>
      <path class="ribbon-tail" d="M197 382 L 184 424 L 190 420 L 194 426 L 201 384 Z"/>
      <path class="ribbon-tail" d="M203 382 L 218 422 L 212 419 L 208 425 L 199 384 Z"/>
      <ellipse class="ribbon-knot" cx="200" cy="381" rx="7" ry="6"/>
    </svg>`;
}

// The most relevant cited meaning and its source, as sent by the API.
function topMeaning(flower) {
  return flower.cited_meanings?.[0] || { phrase: flower.meanings[0], source: "" };
}

function renderTags(flowers) {
  $("#tags").innerHTML = flowers.map((flower, index) => {
    const top = topMeaning(flower);
    return `
    <li class="tag${index === 0 ? " tag--lead" : ""}">
      <div class="tag__photo">${photoOrSwatch(flower)}</div>
      <div class="tag__head">
        <h4 class="tag__name">${escapeHtml(flowerLabel(flower))}</h4>
        <span class="tag__count">${flower.quantity} ${flower.quantity === 1 ? "stem" : "stems"}</span>
      </div>
      <p class="tag__why">${escapeHtml(flower.why_chosen)}</p>
      <p class="tag__meaning"><q>${escapeHtml(top.phrase)}</q>${top.source ? `, ${escapeHtml(top.source)}` : ""}</p>
      <button type="button" class="tag__more" data-index="${index}">Read more<span class="visually-hidden"> about ${escapeHtml(flowerLabel(flower))}, with all meanings and sources</span></button>
    </li>`;
  }).join("");
  document.querySelectorAll(".tag__more").forEach((button) =>
    button.addEventListener("click", () => openDialog(lastFlowers[Number(button.dataset.index)])));
}

const capital = (word) => word.charAt(0).toUpperCase() + word.slice(1);
const pct = (share) => `${Math.round(share * 100)}%`;

// How well one feeling comes through, compared with its weight in the message.
function feelingStatus(aim, got) {
  if (got >= aim * 1.5) return { word: "Stronger", level: "over" };
  if (got >= aim * 0.75) return { word: "Comes through", level: "ok" };
  if (got >= aim * 0.35) return { word: "Weaker", level: "soft" };
  return { word: "Barely there", level: "low" };
}

// Flowers that supply a real part of one feeling, from the API's per-flower emotions_carried.
function carriers(flowers, emotion) {
  return flowers
    .map((flower) => ({ flower, share: flower.reasoning?.emotions_carried?.find((c) => c.emotion === emotion)?.share_supplied || 0 }))
    .filter((c) => c.share >= 0.15)
    .sort((a, b) => b.share - a.share)
    .map((c) => flowerLabel(c.flower).toLowerCase());
}

function listWords(words) {
  return words.length < 2 ? words.join("") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
}

function renderMix(reasoning, flowers) {
  const aimed = Object.entries(reasoning.target_mix).filter(([, share]) => share >= 0.05);
  const delivered = reasoning.bouquet_mix;
  const max = Math.max(...aimed.map(([l, a]) => Math.max(a, delivered[l] || 0)), 0.01);
  const rows = aimed.map(([label, aim]) => ({ label, aim, got: delivered[label] || 0, status: feelingStatus(aim, delivered[label] || 0) }));

  const clear = rows.filter((r) => r.status.level === "ok" || r.status.level === "over");
  const weak = rows.filter((r) => r.status.level === "soft" || r.status.level === "low");
  $("#why-verdict").textContent = !rows.length ? "Your message carries no strong feeling, so the bouquet stays gentle and neutral."
    : weak.length === 0 ? `Yes. All ${rows.length === 1 ? "of it" : rows.length + " feelings"} from your message come through.`
    : `${clear.length * 2 >= rows.length ? "Mostly" : "Partly"}. ${clear.length} of ${rows.length} feelings come through. ${listWords(weak.map((r) => capital(r.label)))} ${weak.length === 1 ? "is" : "are"} weaker in the flowers than in your message.`;

  $("#mix").innerHTML = rows.map(({ label, aim, got, status }) => {
    const by = carriers(flowers, label);
    return `<li class="mix__row">
      <div class="mix__head">
        <span class="mix__label">${escapeHtml(capital(label))}</span>
        <span class="mix__status mix__status--${status.level}">${status.word}</span>
      </div>
      <div class="mix__track" role="img" aria-label="${escapeHtml(capital(label))}: the flowers say ${pct(got)}, your message says ${pct(aim)}">
        <span class="mix__fill" style="width:${(got / max) * 100}%"></span>
        <span class="mix__mark" style="left:${(aim / max) * 100}%"></span>
      </div>
      <p class="mix__numbers"><span>Flowers ${pct(got)}</span><span>Your message ${pct(aim)}</span></p>
      <p class="mix__by">${by.length ? `Carried by ${escapeHtml(listWords(by))}` : "No flower carries it strongly"}</p>
    </li>`;
  }).join("");

  const extras = Object.entries(delivered).filter(([label, share]) => !reasoning.target_mix[label] && share >= 0.05);
  const extraText = extras.length
    ? `The flowers also add a touch of ${listWords(extras.map(([label, share]) => `${label} (${pct(share)})`))}, from meanings that travel with them.`
    : "";
  const leftOut = reasoning.ranked_but_not_used.length
    ? `Close runners-up: ${listWords(reasoning.ranked_but_not_used.map((name) => name.charAt(0) + name.slice(1).toLowerCase()))}. Adding them would pull the bouquet away from your message, or break a size or color rule.`
    : "";
  $("#why-extra").textContent = extraText;
  $("#why-left-out").textContent = leftOut;
}

function renderResult(body) {
  const bouquet = body.bouquet;
  lastFlowers = bouquet.flowers;
  const lead = bouquet.flowers[0];
  $("#result-intent").textContent = body.intent;
  $("#result-headline").textContent = `${bouquet.total_stems} stems, with ${flowerLabel(lead).toLowerCase()} in the lead.`;
  $("#facts").innerHTML = `
    <div><dt>Match to your intent</dt><dd>${Math.round((bouquet.emotional_alignment || 0) * 100)}%</dd></div>
    <div><dt>Flowers</dt><dd>${bouquet.flowers.length}</dd></div>
    <div><dt>Stems</dt><dd>${bouquet.total_stems}</dd></div>`;
  renderBouquet(bouquet.flowers);
  renderTags(bouquet.flowers);
  const reasoning = bouquet.reasoning;
  renderMix(reasoning, bouquet.flowers);
  const notes = [...body.warnings, ...body.limitations].filter((note) => !/price/i.test(note));
  $("#notes").innerHTML = notes.map((note) => `<li>${escapeHtml(note)}</li>`).join("");
  $("#credits").innerHTML = bouquet.flowers.filter((f) => f.image_credit).map((f) => {
    const c = f.image_credit;
    return `<li>${escapeHtml(flowerLabel(f))}: photo by ${escapeHtml(c.author || "unknown author")},
      <a href="${escapeHtml(c.license_url || c.source)}" rel="noopener" target="_blank">${escapeHtml(c.license)}</a>,
      <a href="${escapeHtml(c.source)}" rel="noopener" target="_blank">source on Wikimedia Commons</a>${f.cutout_url ? "; background removed for the bouquet drawing" : ""}</li>`;
  }).join("") || "<li>No photos in this bouquet.</li>";
  result.hidden = false;
  $("#result-title").focus?.();
  result.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

function openDialog(flower) {
  const dialog = $("#flower-dialog");
  const credit = flower.image_credit;
  const rows = flower.meanings.map((meaning) => `<tr><td>"${escapeHtml(meaning)}"</td></tr>`).join("");
  $("#dialog-body").innerHTML = `
    <h2 id="dialog-title">${escapeHtml(flowerLabel(flower))}</h2>
    <p class="sci">${escapeHtml(flower.scientific_name)}</p>
    <div class="dialog-photo">${photoOrSwatch(flower)}</div>
    <p><strong>Why it is here.</strong> ${escapeHtml(flower.why_chosen)}</p>
    <p><strong>What the sources say.</strong> ${escapeHtml(flower.explanation)}</p>
    <table><thead><tr><th>Meanings used for your message</th></tr></thead><tbody>${rows}</tbody></table>
    <p><strong>Sources for this flower:</strong> ${flower.sources.map((s) => escapeHtml(SOURCE_NAMES[s] || s)).join(", ")}</p>
    ${credit ? `<p>Photo by ${escapeHtml(credit.author || "unknown author")}, <a href="${escapeHtml(credit.license_url || credit.source)}" target="_blank" rel="noopener">${escapeHtml(credit.license)}</a>, <a href="${escapeHtml(credit.source)}" target="_blank" rel="noopener">Wikimedia Commons</a>${flower.cutout_url ? ". The bouquet drawing uses a copy with the background removed" : ""}.</p>` : "<p>No reviewed photo yet, so the card shows the flower's color.</p>"}`;
  dialog.showModal();
}

// Clicking the dark backdrop closes the dialog; Escape works natively.
$("#flower-dialog").addEventListener("click", (event) => {
  if (event.target === event.currentTarget) event.currentTarget.close();
});

updateCount();

// The training notice shows only when the server keeps messages.
fetch("/health").then((response) => response.json())
  .then((health) => { $("#keep").hidden = !health.collecting_messages; })
  .catch(() => {});
