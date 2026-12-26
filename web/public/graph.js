// The Graph tab: a block diagram of the pipelines from /graph/topology, with
// live link and block stats from /graph/stats, and live previews of what debug
// blocks receive (from the debug web plugin, over WebSockets).
// Uses h(), api(), API and setStatus() from app.js.
"use strict";

const GRAPH_POLL_MS = 1000;
const SVG_NS = "http://www.w3.org/2000/svg";
const G = { NODE_W: 250, HEAD_H: 70, PORT_H: 26, COL_GAP: 150, STACK_GAP: 28, BAND_HEAD: 36, BAND_PAD: 18, MARGIN: 18 };
// previews in debug nodes: 2D fits the node width up to MAX_H tall; 1D (height 1) is a bar
const PV = { MAX_H: 180, BAR_H: 28, UNKNOWN_H: 120, CAPTION_H: 20, PAD: 10, FPS: 30, RETRY_MS: 2000 };
const ZOOM = { MIN: 0.3, MAX: 2.5, STEP: 1.2, KEY: "tipp.graph.zoom" };

const graphEl = document.getElementById("graph-view");
let topo = null; // /graph/topology
let taps = {}; // /debug/taps: "p/b" -> {port: {spec}}; empty if the debug plugin isn't mounted
let previews = []; // [{pipeline, block, port, canvas, caption, ws, frames, retry}]
let streaming = false;
let size = { width: 0, height: 0 }; // the diagram's natural size, for zooming
let zoom = localStorage.getItem(ZOOM.KEY) ?? 1; // a number, or "fit"
let svgEl = null, scrollEl = null, zoomLabel = null;
let prevStats = null; // the last /graph/stats, for rates
let pollTimer = null;
let linkViews = new Map(); // "src>dst" -> {path, label, title, cells}
let blockViews = new Map(); // "p/b" -> {g, line, badge, title, cells}

/** Create an SVG element: s("rect", {x: 1}, child...). */
function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined));
  return el;
}

const linkKey = (l) => `${l.src}>${l.dst}`;
const num = (v, digits = 1) => (v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits));

// -- showing and polling ---------------------------------------------------

async function graphShow() {
  if (!topo) await loadTopology();
  if (topo && !pollTimer) poll();
  if (topo) openStreams();
}

function graphHide() {
  clearTimeout(pollTimer);
  pollTimer = null;
  closeStreams();
}

async function graphRefresh() {
  graphHide();
  topo = null;
  taps = {};
  prevStats = null;
  await graphShow();
}

async function loadTopology() {
  try {
    [topo, taps] = await Promise.all([
      api("GET", "/graph/topology"),
      api("GET", "/debug/taps").catch(() => ({})), // not mounted: no previews
    ]);
  } catch (e) {
    const missing = e.message === "Not Found";
    setStatus(missing ? "connected · the graph web plugin isn't mounted" : `can't reach the tipp API: ${e.message}`, missing);
    graphEl.replaceChildren(h("p", { class: "empty" },
      missing ? "Add graph: {} under system.webserver.plugins in the config to see the graph." : "Waiting for tipp…"));
    return;
  }
  render();
}

async function poll() {
  pollTimer = setTimeout(poll, GRAPH_POLL_MS);
  let stats;
  try {
    stats = await api("GET", "/graph/stats");
  } catch (e) {
    setStatus(`can't reach the tipp API: ${e.message}`, false);
    prevStats = null;
    return;
  }
  if (currentTab() !== "graph") return;
  update(stats, prevStats);
  prevStats = stats;
}

// -- layout ----------------------------------------------------------------

/** Columns by longest path from the sources; rows by pipeline, stacking blocks that share a column. */
function layout() {
  const blocks = new Map(); // "p/b" -> node
  for (const p of topo.pipelines) {
    for (const b of p.blocks) {
      const inputs = Object.keys(b.inputs), outputs = Object.keys(b.outputs);
      const key = `${p.id}/${b.id}`;
      const pv = Object.entries(taps[key] ?? {}).map(([port, t]) => previewBox(port, t.spec));
      const portsH = G.HEAD_H + Math.max(inputs.length, outputs.length, 1) * G.PORT_H + 8;
      blocks.set(key, {
        key, pipeline: p.id, ...b, inPorts: inputs, outPorts: outputs, col: 0, previews: pv, portsH,
        h: portsH + pv.reduce((sum, v) => sum + v.boxH + PV.CAPTION_H + PV.PAD, 0),
      });
    }
  }
  const edges = topo.links.filter((l) => l.src_block && l.dst_block && l.src_block !== l.dst_block);
  for (let pass = 0; pass < blocks.size; pass++) { // longest path; a cycle stops after |blocks| passes
    let changed = false;
    for (const e of edges) {
      const a = blocks.get(e.src_block), b = blocks.get(e.dst_block);
      if (b.col < a.col + 1) { b.col = a.col + 1; changed = true; }
    }
    if (!changed) break;
  }

  // within a column, order nodes by where the blocks feeding them sit, so chains stay straight
  const rank = new Map(); // key -> position in its column
  const feeders = new Map(); // key -> source keys
  for (const e of edges) feeders.set(e.dst_block, [...(feeders.get(e.dst_block) ?? []), e.src_block]);
  const order = (nodes) => {
    const cols = new Map();
    for (const n of nodes) cols.set(n.col, [...(cols.get(n.col) ?? []), n]);
    const sorted = [];
    for (const col of [...cols.keys()].sort((a, b) => a - b)) {
      const inCol = cols.get(col).map((n, i) => {
        const ranks = (feeders.get(n.key) ?? []).map((k) => rank.get(k)).filter((r) => r !== undefined);
        return { n, key: ranks.length ? ranks.reduce((a, b) => a + b, 0) / ranks.length : i };
      });
      inCol.sort((a, b) => a.key - b.key).forEach(({ n }, i) => { rank.set(n.key, i); sorted.push(n); });
    }
    return sorted;
  };

  const bands = [];
  let y = G.MARGIN;
  let maxCol = 0;
  for (const p of topo.pipelines) {
    const nodes = order([...blocks.values()].filter((n) => n.pipeline === p.id));
    const stacks = new Map(); // col -> next y offset
    let tallest = 0;
    for (const n of nodes) {
      const off = stacks.get(n.col) ?? 0;
      n.x = G.MARGIN + n.col * (G.NODE_W + G.COL_GAP);
      n.y = y + G.BAND_HEAD + off;
      stacks.set(n.col, off + n.h + G.STACK_GAP);
      tallest = Math.max(tallest, off + n.h);
      maxCol = Math.max(maxCol, n.col);
    }
    const height = G.BAND_HEAD + Math.max(tallest, 24) + G.BAND_PAD;
    bands.push({ id: p.id, y, height, empty: !nodes.length });
    y += height + G.BAND_PAD;
  }
  const width = G.MARGIN * 2 + (maxCol + 1) * G.NODE_W + maxCol * G.COL_GAP + 90; // room for stubs
  return { blocks, bands, width, height: y };
}

const portY = (node, i) => node.y + G.HEAD_H + i * G.PORT_H + G.PORT_H / 2;

/** A debug input's preview size, from its spec ("43x40@anyfps"); unknown sizes get a box the frame is fitted into. */
function previewBox(port, spec) {
  const m = /^(\d+)x(\d+)@/.exec(spec ?? "");
  const innerW = G.NODE_W - 24;
  if (!m) return { port, boxH: PV.UNKNOWN_H, label: "" };
  const w = Number(m[1]), hh = Number(m[2]);
  const boxH = hh === 1 ? PV.BAR_H : Math.max(PV.BAR_H, Math.min(PV.MAX_H, Math.round((innerW * hh) / w)));
  return { port, boxH, label: `${w}×${hh}` };
}

// -- rendering -------------------------------------------------------------

function render() {
  closeStreams();
  previews = [];
  const { blocks, bands, width, height } = layout();
  size = { width, height };
  linkViews = new Map();
  blockViews = new Map();
  const svg = s("svg", { class: "graph", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "pipeline diagram" });
  svgEl = svg;

  for (const b of bands) {
    svg.append(s("g", { class: "band" },
      s("rect", { x: 4, y: b.y, width: width - 8, height: b.height, rx: 10 }),
      s("text", { x: G.MARGIN, y: b.y + 23, class: "band-name" }, b.id.toUpperCase()),
    ));
  }

  const edgeLayer = s("g");
  const nodeLayer = s("g");
  svg.append(edgeLayer, nodeLayer);

  for (const n of blocks.values()) {
    const g = s("g", {
      class: "node", tabindex: 0, role: "link", "aria-label": `${n.key}, ${n.plugin}: open its card`,
      onclick: () => openCard(n), onkeydown: (e) => { if (e.key === "Enter") openCard(n); },
      onmouseenter: () => highlight(n.key), onmouseleave: () => highlight(null),
      onfocus: () => highlight(n.key), onblur: () => highlight(null),
    },
    );
    const title = s("title", {}, `${n.key} (${n.plugin}) — click to open its card`);
    const line = s("text", { x: n.x + 14, y: n.y + 60, class: "node-stats" }, "…");
    const badge = s("text", { x: n.x + G.NODE_W - 12, y: n.y + 23, class: "node-badge", "text-anchor": "end" });
    g.append(
      title,
      s("rect", { x: n.x, y: n.y, width: G.NODE_W, height: n.h, rx: 9 }),
      s("text", { x: n.x + 14, y: n.y + 23, class: "node-name" }, n.id),
      s("text", { x: n.x + 14, y: n.y + 41, class: "node-plugin" }, n.plugin),
      line, badge,
    );
    let py = n.y + n.portsH;
    for (const v of n.previews) {
      const canvas = h("canvas", { width: 1, height: 1, class: "preview-canvas" });
      const caption = h("div", { class: "preview-caption" }, `${v.port}${v.label ? ` · ${v.label}` : ""} · waiting…`);
      const fo = s("foreignObject", { x: n.x + 12, y: py, width: G.NODE_W - 24, height: v.boxH + PV.CAPTION_H });
      fo.append(h("div", { class: "preview", style: `height: ${v.boxH + PV.CAPTION_H}px` },
        h("div", { class: "preview-box", style: `height: ${v.boxH}px` }, canvas), caption));
      g.append(fo);
      previews.push({ pipeline: n.pipeline, block: n.id, port: v.port, label: v.label, canvas, caption, ws: null, frames: 0, retry: null });
      py += v.boxH + PV.CAPTION_H + PV.PAD;
    }
    blockViews.set(n.key, { g, line, badge, title, node: n });
    n.inPorts.forEach((id, i) => g.append(
      s("circle", { cx: n.x, cy: portY(n, i), r: 5, class: "port" }),
      s("text", { x: n.x + 12, y: portY(n, i) + 5, class: "port-name" }, id, s("title", {}, `${id}: ${n.inputs[id]}`)),
    ));
    n.outPorts.forEach((id, i) => g.append(
      s("circle", { cx: n.x + G.NODE_W, cy: portY(n, i), r: 5, class: "port" }),
      s("text", { x: n.x + G.NODE_W - 12, y: portY(n, i) + 5, class: "port-name", "text-anchor": "end" }, id,
        s("title", {}, `${id}: ${n.outputs[id]}`)),
    ));
    nodeLayer.append(g);
  }

  const portId = (full, pipeline) => full.slice(pipeline.length + 1); // "p.g.port" -> "g.port"
  for (const l of topo.links) {
    const src = l.src_block && blocks.get(l.src_block);
    if (!src) continue; // nothing sends on an unbound output: table only
    const x1 = src.x + G.NODE_W, y1 = portY(src, src.outPorts.indexOf(portId(l.src, src.pipeline)));
    const dst = l.dst_block && blocks.get(l.dst_block);
    let x2, y2;
    if (dst) {
      x2 = dst.x;
      y2 = portY(dst, dst.inPorts.indexOf(portId(l.dst, dst.pipeline)));
    } else {
      x2 = x1 + 70; // a stub to an input no block bound
      y2 = y1 + 14;
    }
    const dx = Math.max(50, Math.abs(x2 - x1) / 2);
    const path = s("path", { d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}` });
    const title = s("title", {});
    // the label sits on the flat end of the curve, just before the input: inputs are a port apart, so labels don't collide
    const label = dst
      ? s("text", { x: x2 - 12, y: y2 - 7, "text-anchor": "end", class: "edge-label" }, "…")
      : s("text", { x: x1 + 12, y: y1 - 7, class: "edge-label" }, "…");
    const g = s("g", { class: "edge" + (l.bound ? " idle" : " unbound"), "data-src": l.src_block, "data-dst": l.dst_block ?? "" }, title, path, label);
    if (!dst) g.append(s("text", { x: x2 + 6, y: y2 + 4, class: "edge-label" }, `${l.dst} (not bound)`));
    edgeLayer.append(g);
    linkViews.set(linkKey(l), { g, label, title });
  }

  // the link table
  const tbody = h("tbody");
  for (const l of topo.links) {
    const cells = Object.fromEntries(["fps", "latency", "drops", "delivered", "dropped"].map((k) => [k, h("td", { class: "num" }, "–")]));
    tbody.append(h("tr", {},
      h("td", {}, h("code", {}, l.src), " → ", h("code", {}, l.dst), l.bound ? null : h("span", { class: "warn" }, " not bound")),
      h("td", {}, h("code", {}, l.spec)),
      cells.fps, cells.latency, cells.drops, cells.delivered, cells.dropped,
    ));
    const view = linkViews.get(linkKey(l)) ?? {};
    linkViews.set(linkKey(l), { ...view, cells });
  }
  const blockBody = h("tbody");
  for (const n of blocks.values()) {
    const cols = ["state", "fps", "ticks", "skipped", "proc", "busy", "errors"];
    const cells = Object.fromEntries(cols.map((k) => [k, h("td", { class: k === "state" ? "" : "num" }, "–")]));
    cells.error = h("td", { class: "error-text" });
    blockBody.append(h("tr", {},
      h("td", {}, h("code", {}, n.key)), h("td", {}, n.plugin),
      cols.map((k) => cells[k]), cells.error,
    ));
    blockViews.get(n.key).cells = cells;
  }

  const unbound = topo.pipelines.flatMap((p) => [
    ...p.unbound.inputs.map((id) => `input ${p.id}.${id}`),
    ...p.unbound.outputs.map((id) => `output ${p.id}.${id}`),
  ]);

  zoomLabel = h("output", { class: "zoom-level" });
  scrollEl = h("div", { class: "graph-scroll" }, svg);
  graphEl.replaceChildren(...[
    h("div", { class: "graph-tools" },
      h("button", { type: "button", title: "Zoom out", "aria-label": "Zoom out", onclick: () => setZoom(currentZoom() / ZOOM.STEP) }, "−"),
      zoomLabel,
      h("button", { type: "button", title: "Zoom in", "aria-label": "Zoom in", onclick: () => setZoom(currentZoom() * ZOOM.STEP) }, "+"),
      h("button", { type: "button", onclick: () => setZoom(1) }, "100%"),
      h("button", { type: "button", onclick: () => setZoom("fit") }, "Fit"),
      previews.length ? h("span", { class: "hint" }, `${previews.length} live preview${previews.length > 1 ? "s" : ""} from debug blocks`) : null,
    ),
    scrollEl,
    h("div", { class: "legend" },
      h("span", { class: "key flowing" }, "flowing"), h("span", { class: "key idle" }, "idle"),
      h("span", { class: "key dropping" }, "dropping frames"), h("span", { class: "key unbound" }, "input not bound"),
      h("span", {}, "Latency is how long frames wait at the input before the block takes them."),
    ),
    h("table", { class: "links" },
      h("thead", {}, h("tr", {},
        ["Link", "Spec", "fps", "Latency avg / max (ms)", "Drops/s", "Delivered", "Dropped"].map((t) => h("th", {}, t)))),
      tbody,
    ),
    h("h2", { class: "table-title" }, "Blocks"),
    h("table", { class: "links" },
      h("thead", {}, h("tr", {},
        ["Block", "Plugin", "State", "Frames/s", "Ticks/s", "Skipped/s", "Time per call avg / max (ms)", "Busy", "Errors", "Last error"]
          .map((t) => h("th", {}, t)))),
      blockBody,
    ),
    unbound.length ? h("p", { class: "hint" }, `Declared but not bound by any block: ${unbound.join(", ")}.`) : null,
  ].filter(Boolean));
  applyZoom();
  if (currentTab() === "graph") openStreams();
}

// -- zoom and highlighting -------------------------------------------------

/** The scale "fit" means right now: the diagram's whole width in view (scroll down for the rest), never above 100%. */
function fitScale() {
  if (!scrollEl || !size.width) return 1;
  return Math.max(ZOOM.MIN, Math.min(1, (scrollEl.clientWidth - 2) / size.width));
}

const currentZoom = () => (zoom === "fit" ? fitScale() : zoom);

function setZoom(z) {
  zoom = z === "fit" ? "fit" : Math.min(ZOOM.MAX, Math.max(ZOOM.MIN, z));
  localStorage.setItem(ZOOM.KEY, String(zoom));
  applyZoom();
}

function applyZoom() {
  if (!svgEl) return;
  if (zoom !== "fit") zoom = Number(zoom) || 1;
  const z = currentZoom();
  svgEl.setAttribute("width", Math.round(size.width * z));
  svgEl.setAttribute("height", Math.round(size.height * z));
  zoomLabel.textContent = `${Math.round(z * 100)}%${zoom === "fit" ? " (fit)" : ""}`;
}
window.addEventListener("resize", () => { if (zoom === "fit") applyZoom(); });

/** Emphasise a block and its links (null: back to normal). */
function highlight(key) {
  if (!svgEl) return;
  svgEl.classList.toggle("focusing", key !== null);
  const linked = new Set([key]);
  for (const g of svgEl.querySelectorAll(".edge")) {
    const on = key !== null && (g.dataset.src === key || g.dataset.dst === key);
    g.toggleAttribute("data-hl", on);
    if (on) { linked.add(g.dataset.src); linked.add(g.dataset.dst); }
  }
  for (const [k, v] of blockViews) v.g.toggleAttribute("data-hl", key !== null && linked.has(k));
}

// -- live previews ---------------------------------------------------------

function openStreams() {
  if (streaming || !previews.length) return;
  streaming = true;
  for (const pv of previews) connect(pv);
}

function closeStreams() {
  streaming = false;
  for (const pv of previews) {
    clearTimeout(pv.retry);
    pv.retry = null;
    if (pv.ws) { pv.ws.onclose = null; pv.ws.close(); pv.ws = null; }
  }
}

function connect(pv) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const path = [pv.pipeline, pv.block, pv.port].map(encodeURIComponent).join("/");
  const ws = new WebSocket(`${proto}://${location.host}${API}/debug/taps/${path}/stream?fps=${PV.FPS}`);
  ws.binaryType = "arraybuffer";
  pv.ws = ws;
  pv.frames = 0;
  pv.since = performance.now();
  ws.onmessage = (e) => drawPreview(pv, e.data);
  ws.onclose = (e) => {
    pv.ws = null;
    pv.caption.textContent = `${pv.port} · ${e.code === 4404 ? e.reason || "not found" : "reconnecting…"}`;
    if (streaming && e.code !== 4404) pv.retry = setTimeout(() => { if (streaming) connect(pv); }, PV.RETRY_MS);
  };
}

function drawPreview(pv, buf) {
  const head = new DataView(buf, 0, 4);
  const w = head.getUint16(0, true), hh = head.getUint16(2, true);
  if (buf.byteLength !== 4 + w * hh * 4) return;
  const c = pv.canvas;
  if (c.width !== w || c.height !== hh) { c.width = w; c.height = hh; c.classList.toggle("bar", hh === 1); }
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(buf, 4), w, hh), 0, 0);
  pv.frames++;
  const now = performance.now();
  if (now - pv.since >= 1000) {
    pv.caption.textContent = `${pv.port} · ${w}×${hh} · ${Math.round((pv.frames * 1000) / (now - pv.since))} fps`;
    pv.frames = 0;
    pv.since = now;
  } else if (pv.caption.textContent.endsWith("waiting…") || pv.caption.textContent.endsWith("reconnecting…")) {
    pv.caption.textContent = `${pv.port} · ${w}×${hh}`;
  }
}

function update(stats, prev) {
  const dt = prev ? stats.time - prev.time : 0;
  const prevLinks = new Map((prev?.links ?? []).map((l) => [linkKey(l), l]));
  let flowing = 0, dropping = 0;
  for (const l of stats.links) {
    const view = linkViews.get(linkKey(l));
    if (!view) continue;
    const input = stats.inputs[l.dst];
    const before = prevLinks.get(linkKey(l));
    const fps = before && dt > 0 ? (l.delivered - before.delivered) / dt : null;
    const prevInput = prev?.inputs[l.dst];
    const drops = input && prevInput && dt > 0 ? (input.dropped - prevInput.dropped) / dt : null;

    view.cells.fps.textContent = num(fps);
    view.cells.latency.textContent = input ? `${num(input.latency_ms, 2)} / ${num(input.latency_max_ms, 2)}` : "–";
    view.cells.drops.textContent = num(drops);
    view.cells.delivered.textContent = l.delivered.toLocaleString();
    view.cells.dropped.textContent = input ? input.dropped.toLocaleString() : "–";

    if (!view.g) continue; // not drawn (unbound output)
    const isUnbound = view.g.classList.contains("unbound");
    const state = isUnbound ? "unbound" : drops > 0 ? "dropping" : fps > 0 ? "flowing" : "idle";
    view.g.setAttribute("class", `edge ${state}`);
    flowing += state === "flowing" || state === "dropping";
    dropping += state === "dropping";
    const parts = [fps === null ? "…" : `${num(fps)} fps`];
    if (input) parts.push(`${num(input.latency_ms, 1)} ms`);
    if (drops > 0) parts.push(`${num(drops)} drops/s`);
    view.label.textContent = isUnbound ? "not bound" : parts.join(" · ");
    view.title.textContent = `${l.src} → ${l.dst}\n${num(fps)} fps, ${l.delivered} delivered` +
      (input ? `\nqueue wait ${num(input.latency_ms, 2)} ms avg, ${num(input.latency_max_ms, 2)} ms max` +
        `\n${input.dropped} dropped (${num(drops)}/s)` : "");
  }
  const failing = updateBlocks(stats, prev, dt);
  setStatus(`connected · ${stats.links.length} links, ${flowing} flowing` + (dropping ? `, ${dropping} dropping frames` : "") +
    (failing ? ` · ${failing} block${failing > 1 ? "s" : ""} failing` : ""), !failing);
}

const BUSY_WARN = 0.8; // a block busier than this is close to falling behind

/** Update nodes and the blocks table; returns how many blocks are failing (crashed, or erroring now). */
function updateBlocks(stats, prev, dt) {
  let failing = 0;
  for (const [key, b] of Object.entries(stats.blocks ?? {})) {
    const view = blockViews.get(key);
    if (!view) continue;
    const before = prev?.blocks?.[key];
    const rate = (k) => (before && dt > 0 ? (b[k] - before[k]) / dt : null);
    const fps = rate("frames"), tps = rate("ticks"), skipped = rate("ticks_skipped"), busy = rate("busy_s"), errs = rate("errors");
    const tickFps = view.node.tick_fps;

    const cls = b.state === "failed" || errs > 0 ? "failing" : busy > BUSY_WARN || skipped > 0 ? "busy" : "";
    view.g.setAttribute("class", `node ${cls}`);
    failing += cls === "failing";
    view.badge.textContent = b.state === "failed" ? "failed" : errs > 0 ? `⚠ ${b.errors.toLocaleString()}` : b.state === "running" ? "" : b.state;

    const calls = (fps ?? 0) + (tps ?? 0);
    view.line.textContent = b.state === "failed" ? (b.last_error ?? "crashed").slice(0, 30)
      : busy === null ? "…" : `${num(b.proc_ms, 1)} ms · ${num(busy * 100, 0)}% busy · ${num(calls)}/s`;
    view.title.textContent = `${key} (${view.node.plugin}) — click to open its card\n` +
      `state ${b.state}` + (b.uptime_s !== null ? `, up ${fmtDuration(b.uptime_s)}` : "") +
      `\n${num(fps)} frames/s, ${num(tps)} ticks/s` + (tickFps ? ` of ${tickFps}` : "") + (skipped > 0 ? `, ${num(skipped)} skipped/s` : "") +
      `\n${num(b.proc_ms, 2)} ms per call avg, ${num(b.proc_max_ms, 2)} ms max, ${num(busy === null ? null : busy * 100, 0)}% busy` +
      `\n${b.errors} errors` + (b.last_error ? `; last: ${b.last_error}` : "");

    const c = view.cells;
    c.state.textContent = b.state;
    c.state.className = `state-${b.state}`;
    c.fps.textContent = num(fps);
    c.ticks.textContent = tickFps ? `${num(tps)} / ${tickFps}` : "–";
    c.skipped.textContent = tickFps ? num(skipped) : "–";
    c.proc.textContent = `${num(b.proc_ms, 2)} / ${num(b.proc_max_ms, 2)}`;
    c.busy.textContent = busy === null ? "–" : `${num(busy * 100, 0)}%`;
    c.errors.textContent = b.errors.toLocaleString();
    c.errors.classList.toggle("warn", errs > 0);
    c.error.textContent = b.last_error ?? "";
  }
  return failing;
}

function fmtDuration(seconds) {
  const s = Math.floor(seconds), d = Math.floor(s / 86400), hh = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${hh}h` : hh ? `${hh}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
}

function openCard(node) {
  scrollToCard = cardId(node.pipeline, node.id);
  location.hash = "#blocks";
}

showTab();
