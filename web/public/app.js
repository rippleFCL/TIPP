// tipp control: a small UI for tipp's web plugins. nginx proxies /api/ to tipp's
// webserver (see ../nginx.conf), which mounts the control web plugin at /control,
// canvas at /canvas and graph at /graph. The Graph tab lives in graph.js.
"use strict";

const API = "/api";
const DEBOUNCE_MS = 120; // while dragging a slider or colour picker
const PAINT_FLUSH_MS = 50; // how often brush strokes are sent

const statusEl = document.getElementById("status");
const main = document.getElementById("pipelines");
const cardId = (pipeline, block) => `block-${pipeline}-${block}`;
let scrollToCard = null; // set by the graph when a block is clicked

// -- tabs: #graph (graph.js) and #blocks (this file) -----------------------

const tabs = { graph: document.getElementById("graph-view"), blocks: main };
const currentTab = () => (location.hash === "#blocks" ? "blocks" : "graph");

function showTab() {
  const tab = currentTab();
  for (const [name, el] of Object.entries(tabs)) {
    el.hidden = name !== tab;
    document.getElementById(`tab-${name}`).classList.toggle("active", name === tab);
  }
  if (tab === "graph") { graphShow(); } else { graphHide(); load(); }
}
window.addEventListener("hashchange", showTab);
document.getElementById("refresh").addEventListener("click", () => (currentTab() === "graph" ? graphRefresh() : load()));
// coming back to the page refreshes it (browsers throttle the graph's polling while it's hidden)
document.addEventListener("visibilitychange", () => { if (!document.hidden) showTab(); });

// -- helpers ---------------------------------------------------------------

/** Create an element: h("div", {class: "x", onclick: fn}, child, "text", ...). */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  // value last: a range input clamps and rounds it to the min/max/step set so far
  const entries = Object.entries(attrs).sort(([a], [b]) => (a === "value") - (b === "value"));
  for (const [k, v] of entries) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== "string") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined));
  return el;
}

async function api(method, path, body) {
  const res = await fetch(API + path, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const d = data && data.detail;
    const msg = typeof d === "string" ? d : Array.isArray(d) ? d.map((e) => e.msg).join("; ") : "";
    throw new Error(msg || `${res.status} ${res.statusText}`);
  }
  return data;
}

function setStatus(text, ok) {
  statusEl.textContent = text;
  statusEl.className = "status " + (ok ? "ok" : "bad");
}

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const fmt = (v) => (Array.isArray(v) ? `[${v.join(", ")}]` : String(v));
const isChannels = (p, n) => p.type === "array" && Array.isArray(p.prefixItems) && p.prefixItems.length === n &&
  p.prefixItems.every((i) => i.type === "integer" && i.minimum === 0 && i.maximum === 255);
const isRGB = (p) => isChannels(p, 3);
// [r, g, b] or [r, g, b, a] (e.g. a flash colour): a colour picker plus an opacity slider
const isRGBA = (p) => Array.isArray(p.anyOf) && p.anyOf.some((q) => isChannels(q, 4)) &&
  p.anyOf.every((q) => isChannels(q, 3) || isChannels(q, 4));
// a list of [r, g, b], e.g. noise colours: one picker each, plus add / remove
const isRGBList = (p) => p.type === "array" && p.items && isChannels(p.items, 3);
const toHex = (rgb) => "#" + rgb.map((c) => c.toString(16).padStart(2, "0")).join("");
const isNumberList = (p) => p.type === "array" && ["number", "integer"].includes(p.items?.type) &&
  p.items.minimum !== undefined && p.items.maximum !== undefined;
const fmtNum = (v) => String(Math.round(v * 100) / 100);
const fromHex = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// -- loading and rendering -------------------------------------------------

async function load() {
  let blocks;
  try {
    blocks = await api("GET", "/control/blocks");
  } catch (e) {
    setStatus(`can't reach the tipp API: ${e.message}`, false);
    if (!main.children.length) main.replaceChildren(h("p", { class: "empty" }, "Waiting for tipp…"));
    return;
  }
  let canvases = {};
  try {
    canvases = await api("GET", "/canvas/canvases");
  } catch { /* the canvas web plugin isn't mounted: no paint cards */ }
  const ids = Object.keys(blocks);
  const live = ids.filter((id) => blocks[id].runtime !== null).length;
  const triggered = ids.filter((id) => blocks[id].triggers?.length).length;
  const paintable = Object.keys(canvases).length;
  setStatus(`connected · ${ids.length} blocks, ${live} with runtime settings` +
    (triggered ? `, ${triggered} with triggers` : "") + `, ${paintable} canvases`, true);

  const byPipeline = new Map();
  for (const id of ids) {
    const [pipeline, block] = id.split("/");
    if (!byPipeline.has(pipeline)) byPipeline.set(pipeline, []);
    byPipeline.get(pipeline).push([block, blocks[id]]);
  }
  main.replaceChildren(
    ...[...byPipeline].map(([pipeline, list]) =>
      h("section", { class: "pipeline" },
        h("h2", {}, pipeline),
        h("div", { class: "blocks" }, list.map(([block, info]) => {
          const canvas = canvases[`${pipeline}/${block}`];
          const card = canvas ? paintCard(pipeline, block, canvas, info) : blockCard(pipeline, block, info);
          card.id = cardId(pipeline, block);
          return card;
        })),
      ),
    ),
  );
  if (!ids.length) main.replaceChildren(h("p", { class: "empty" }, "This config has no blocks."));
  if (scrollToCard) {
    const card = document.getElementById(scrollToCard);
    scrollToCard = null;
    if (card) {
      card.scrollIntoView({ block: "center" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1500);
    }
  }
}

/** A row of buttons, one per trigger; each fires it through the control API. */
function triggerRow(pipeline, block, triggers, errorEl) {
  if (!triggers?.length) return null;
  const path = `/control/blocks/${encodeURIComponent(pipeline)}/${encodeURIComponent(block)}/trigger/`;
  return h("div", { class: "row triggers", role: "group", "aria-label": "Triggers" },
    h("small", { class: "hint" }, "Triggers"),
    triggers.map((name) => h("button", {
      type: "button", class: "trigger", title: `Fire ${name}`,
      onclick: async (e) => {
        const btn = e.currentTarget;
        try {
          await api("POST", path + encodeURIComponent(name));
          errorEl.textContent = "";
          btn.classList.add("fired");
          setTimeout(() => btn.classList.remove("fired"), 400);
        } catch (err) {
          errorEl.textContent = err.message;
        }
      },
    }, name)),
  );
}

function blockCard(pipeline, block, info) {
  if (info.runtime === null) {
    const errorEl = h("div", { class: "error", role: "alert" });
    const triggers = triggerRow(pipeline, block, info.triggers, errorEl);
    return h("article", { class: "block" },
      h("header", {}, h("h3", {}, block)),
      triggers ?? h("p", { class: "fixed" }, "No runtime settings."),
      errorEl,
    );
  }
  const path = `/control/blocks/${encodeURIComponent(pipeline)}/${encodeURIComponent(block)}`;
  const state = { runtime: info.runtime, defaults: info.default_runtime };
  const errorEl = h("div", { class: "error", role: "alert" });
  const resetBtn = h("button", { type: "button", title: "Back to the values in the config file" }, "Reset");
  const fieldsEl = h("div");
  const card = h("article", { class: "block" },
    h("header", {}, h("h3", {}, block), resetBtn),
    triggerRow(pipeline, block, info.triggers, errorEl),
    fieldsEl,
    errorEl,
  );

  const render = () => {
    fieldsEl.replaceChildren(
      ...Object.entries(info.schema.properties).map(([name, prop]) => field(name, prop, state, send)),
    );
    resetBtn.disabled = same(state.runtime, state.defaults);
  };
  const markChanged = () => {
    for (const el of fieldsEl.children) {
      el.classList.toggle("changed", !same(state.runtime[el.dataset.name], state.defaults[el.dataset.name]));
    }
    resetBtn.disabled = same(state.runtime, state.defaults);
  };

  async function send(name, value) {
    try {
      state.runtime = await api("PATCH", `${path}/runtime`, { [name]: value });
      errorEl.textContent = "";
      markChanged(); // don't re-render: that would interrupt a slider drag
    } catch (e) {
      errorEl.textContent = e.message;
      render(); // put the control back to the value tipp actually has
    }
  }

  resetBtn.addEventListener("click", async () => {
    try {
      state.runtime = await api("POST", `${path}/runtime/reset`);
      errorEl.textContent = "";
    } catch (e) {
      errorEl.textContent = e.message;
    }
    render();
  });

  render();
  return card;
}

/** One setting: picks a control from its JSON schema. */
function field(name, prop, state, send) {
  const value = state.runtime[name];
  const dflt = state.defaults[name];
  const title = prop.title || name;
  const id = `f-${Math.random().toString(36).slice(2)}`;
  const sendLater = debounce((v) => send(name, v), DEBOUNCE_MS);
  let control;

  if (isRGB(prop)) {
    const code = h("code", {}, fmt(value));
    control = h("div", { class: "row" },
      h("input", {
        id, type: "color", value: toHex(value),
        oninput: (e) => { const rgb = fromHex(e.target.value); code.textContent = fmt(rgb); sendLater(rgb); },
      }),
      code,
    );
  } else if (isRGBA(prop) && Array.isArray(value)) {
    const rgba = [...value.slice(0, 3), value.length > 3 ? value[3] : 255];
    const code = h("code", {}, fmt(rgba));
    const alpha = h("output", {}, `${Math.round((rgba[3] / 255) * 100)}%`);
    const changed = () => { code.textContent = fmt(rgba); alpha.textContent = `${Math.round((rgba[3] / 255) * 100)}%`; sendLater([...rgba]); };
    control = h("div", { class: "sliders" },
      h("div", { class: "row" },
        h("input", {
          id, type: "color", value: toHex(rgba.slice(0, 3)),
          oninput: (e) => { rgba.splice(0, 3, ...fromHex(e.target.value)); changed(); },
        }),
        code,
      ),
      h("div", { class: "row" },
        h("small", { class: "item" }, "opacity"),
        h("input", {
          type: "range", min: 0, max: 255, step: 1, value: rgba[3], "aria-label": `${title} opacity`,
          oninput: (e) => { rgba[3] = Number(e.target.value); changed(); },
        }),
        alpha,
      ),
    );
  } else if (isRGBList(prop) && Array.isArray(value)) {
    const list = value.map((c) => [...c]);
    const least = prop.minItems ?? 1;
    const most = prop.maxItems ?? Infinity;
    control = h("div", { class: "sliders" });
    const render = () => {
      control.replaceChildren(
        ...list.map((c, i) => {
          const code = h("code", {}, fmt(c));
          return h("div", { class: "row" },
            h("small", { class: "item" }, `${i + 1}`),
            h("input", {
              id: i === 0 ? id : undefined, type: "color", value: toHex(c), "aria-label": `${title} ${i + 1}`,
              oninput: (e) => { list[i] = fromHex(e.target.value); code.textContent = fmt(list[i]); sendLater(list.map((x) => [...x])); },
            }),
            code,
            h("button", {
              type: "button", title: "remove this colour", disabled: list.length <= least,
              onclick: () => { list.splice(i, 1); render(); send(name, list.map((x) => [...x])); },
            }, "−"),
          );
        }),
        h("div", { class: "row" },
          h("button", {
            type: "button", title: "add a colour", disabled: list.length >= most,
            onclick: () => { list.push([...list[list.length - 1]]); render(); send(name, list.map((x) => [...x])); },
          }, "+ colour"),
        ),
      );
    };
    render();
  } else if (Array.isArray(prop.enum)) {
    // one of a few choices, e.g. a switch's inputs; names like left_to_right show as "left → right"
    const label = (v) => String(v).replace(/_to_/g, " → ").replace(/_/g, " ");
    control = h("div", { class: "row" },
      h("select", { id, onchange: (e) => send(name, e.target.value) },
        prop.enum.map((v) => h("option", { value: v, selected: v === value }, label(v)))),
    );
  } else if (prop.type === "boolean") {
    control = h("div", { class: "row" },
      h("input", { id, type: "checkbox", checked: value, onchange: (e) => send(name, e.target.checked) }),
    );
  } else if (prop.type === "number" || prop.type === "integer") {
    const int = prop.type === "integer";
    const min = prop.minimum ?? prop.exclusiveMinimum;
    const max = prop.maximum ?? prop.exclusiveMaximum;
    const parse = (s) => (int ? parseInt(s, 10) : parseFloat(s));
    const number = h("input", {
      type: "number", value, step: int ? 1 : "any", min, max,
      onchange: (e) => { const v = parse(e.target.value); if (!Number.isNaN(v)) { if (slider) slider.value = v; send(name, v); } },
    });
    // a slider when the range is bounded and not huge (ports and LED indexes get a box)
    const slider = min !== undefined && max !== undefined && (!int || max - min <= 1000)
      ? h("input", {
          id, type: "range", min, max, value, step: int ? 1 : (max - min) / 200,
          oninput: (e) => { const v = parse(e.target.value); number.value = v; sendLater(v); },
        })
      : null;
    if (!slider) number.id = id;
    control = h("div", { class: "row" }, slider, number);
  } else if (isNumberList(prop) && Array.isArray(value)) {
    // e.g. layers' opacity: one slider per item; the whole list is sent on a change
    const { minimum: min, maximum: max } = prop.items;
    const int = prop.items.type === "integer";
    const list = [...value];
    control = h("div", { class: "sliders" }, value.map((v, i) => {
      const out = h("output", {}, fmtNum(v));
      const label = `${i + 1}${value.length > 1 && i === 0 ? " (bottom)" : ""}${value.length > 1 && i === value.length - 1 ? " (top)" : ""}`;
      return h("div", { class: "row" },
        h("small", { class: "item" }, label),
        h("input", {
          id: i === 0 ? id : undefined, type: "range", min, max, step: int ? 1 : (max - min) / 100, value: v,
          "aria-label": `${title} ${label}`,
          oninput: (e) => { list[i] = Number(e.target.value); out.textContent = fmtNum(list[i]); sendLater([...list]); },
        }),
        out,
      );
    }));
  } else {
    control = h("div", { class: "row" },
      h("input", { id, type: "text", value: value ?? "", onchange: (e) => send(name, e.target.value) }),
    );
  }

  return h("div", { class: "field" + (same(value, dflt) ? "" : " changed"), "data-name": name },
    h("label", { for: id }, h("span", { class: "name" }, title), h("small", { class: "hint" }, `default ${fmt(dflt)}`)),
    control,
    prop.description ? h("div", { class: "hint" }, prop.description) : null,
  );
}

// graph.js loads after this file and starts the app with showTab()

// -- canvases --------------------------------------------------------------

/** All grid cells from (x0, y0) to (x1, y1), so a fast drag leaves no gaps. */
function line(x0, y0, x1, y1) {
  const cells = [];
  const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  let err = dx + dy;
  for (;;) {
    cells.push([x0, y0]);
    if (x0 === x1 && y0 === y1) return cells;
    const e2 = 2 * err;
    if (e2 >= dy) { err += dy; x0 += sx; }
    if (e2 <= dx) { err += dx; y0 += sy; }
  }
}

function paintCard(pipeline, block, info, control) {
  const W = info.width, H = info.height;
  const path = `/canvas/canvases/${encodeURIComponent(pipeline)}/${encodeURIComponent(block)}`;
  const wide = W * 10 > 300;
  const cw = Math.max(3, Math.min(32, Math.floor((wide ? 1000 : 300) / W)));
  const ch = H <= 2 ? Math.max(cw, 32) : cw; // a strip gets tall cells, so it's easy to hit
  const pixels = new Uint8ClampedArray(W * H * 4); // rgba, straight alpha, like the canvas

  const canvas = h("canvas", { width: W * cw, height: H * ch, class: "paint", "aria-label": `${block} canvas, ${W}x${H}` });
  const ctx = canvas.getContext("2d");
  const color = h("input", { type: "color", value: "#ff0000", "aria-label": "brush colour" });
  const opacityOut = h("output", {}, "100%");
  const opacity = h("input", {
    type: "range", min: 0, max: 100, step: 1, value: 100, "aria-label": "brush opacity",
    oninput: () => { opacityOut.textContent = `${opacity.value}%`; },
  });
  const eraser = h("button", { type: "button", "aria-pressed": "false", title: "Paint see-through pixels" }, "Eraser");
  eraser.addEventListener("click", () => {
    const on = eraser.getAttribute("aria-pressed") !== "true";
    eraser.setAttribute("aria-pressed", String(on));
    color.disabled = opacity.disabled = on;
  });
  const brush = () => (eraser.getAttribute("aria-pressed") === "true"
    ? [0, 0, 0, 0] : [...fromHex(color.value), Math.round((opacity.value * 255) / 100)]);
  const errorEl = h("div", { class: "error", role: "alert" });
  const fillBtn = h("button", { type: "button" }, "Fill");
  const clearBtn = h("button", { type: "button", title: "Back to the background colour" }, "Clear");

  // a checkerboard under each cell shows how see-through it is
  const half = Math.max(2, Math.floor(Math.min(cw, ch) / 2));
  const drawCell = (x, y) => {
    const i = (y * W + x) * 4;
    ctx.fillStyle = "#e8e8ea";
    ctx.fillRect(x * cw, y * ch, cw, ch);
    ctx.fillStyle = "#b8b8bd";
    for (let py = 0; py < ch; py += half) {
      for (let px = (py / half) % 2 ? half : 0; px < cw; px += 2 * half) {
        ctx.fillRect(x * cw + px, y * ch + py, Math.min(half, cw - px), Math.min(half, ch - py));
      }
    }
    ctx.fillStyle = `rgba(${pixels[i]}, ${pixels[i + 1]}, ${pixels[i + 2]}, ${pixels[i + 3] / 255})`;
    ctx.fillRect(x * cw, y * ch, cw, ch);
  };
  const drawAll = () => { for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) drawCell(x, y); };

  async function reload() {
    try {
      const res = await fetch(`${API}${path}/frame.rgba`);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      pixels.set(new Uint8Array(await res.arrayBuffer()));
      drawAll();
      errorEl.textContent = "";
    } catch (e) {
      errorEl.textContent = `couldn't load the frame: ${e.message}`;
    }
  }

  // brush: paint locally at once, send batches every PAINT_FLUSH_MS
  const pending = new Map();
  let timer = null;
  let last = null;
  async function flush() {
    timer = null;
    if (!pending.size) return;
    const batch = [...pending.values()];
    pending.clear();
    try {
      await api("PATCH", `${path}/pixels`, { pixels: batch });
    } catch (e) {
      errorEl.textContent = e.message;
      reload(); // show what the canvas really has
    }
  }
  function paintAt(ev) {
    const r = canvas.getBoundingClientRect();
    const x = Math.min(W - 1, Math.max(0, Math.floor(((ev.clientX - r.left) / r.width) * W)));
    const y = Math.min(H - 1, Math.max(0, Math.floor(((ev.clientY - r.top) / r.height) * H)));
    const rgba = brush(); // replaces the pixel, alpha included
    for (const [cx, cy] of last ? line(last[0], last[1], x, y) : [[x, y]]) {
      pixels.set(rgba, (cy * W + cx) * 4);
      drawCell(cx, cy);
      pending.set(`${cx},${cy}`, { x: cx, y: cy, color: rgba });
    }
    last = [x, y];
    timer ??= setTimeout(flush, PAINT_FLUSH_MS);
  }
  canvas.addEventListener("pointerdown", (ev) => { canvas.setPointerCapture(ev.pointerId); last = null; paintAt(ev); });
  canvas.addEventListener("pointermove", (ev) => { if (canvas.hasPointerCapture(ev.pointerId)) paintAt(ev); });
  canvas.addEventListener("pointerup", () => { last = null; });

  fillBtn.addEventListener("click", async () => {
    try {
      await api("POST", `${path}/fill`, { color: brush() });
      errorEl.textContent = "";
    } catch (e) {
      errorEl.textContent = e.message;
    }
    reload();
  });
  clearBtn.addEventListener("click", async () => {
    try {
      await api("POST", `${path}/clear`);
      errorEl.textContent = "";
    } catch (e) {
      errorEl.textContent = e.message;
    }
    reload();
  });

  reload();
  return h("article", { class: "block" + (wide ? " wide" : "") },
    h("header", {}, h("h3", {}, block), h("small", { class: "hint" }, `canvas ${W}×${H} @ ${info.fps} fps`)),
    canvas,
    h("div", { class: "row tools" }, color,
      h("label", { class: "opacity" }, "Opacity ", opacity, opacityOut), eraser, fillBtn, clearBtn),
    triggerRow(pipeline, block, control?.triggers, errorEl),
    errorEl,
  );
}
