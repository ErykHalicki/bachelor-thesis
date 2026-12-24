"""The evaluation GUI's page (gui.py serves it): one HTML document, erykstyle (utils/stream/style.py).

It knows nothing about the robot. Cameras, state names and what the robot provides come from
the harness's describe() through /api/state; state charts are grouped by the name's suffix
(`shoulder_pan.pos` goes in the `pos` chart), each group toggled on or off and remembered
in the browser.
"""

import json

from thesis.utils.stream.style import AXIS, CSS, SERIES

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agent evaluation</title>
<link rel="stylesheet" href="/external/uplot.css">
<script src="/external/uplot.js"></script>
<style>
__CSS__
body { padding: 14px 18px; }
header { display: flex; align-items: center; gap: 18px; margin-bottom: 14px; }
header h1 { font-size: 15px; margin: 0; }
header .health { display: flex; gap: 14px; }
#phase { margin-left: auto; padding: 4px 10px; border: 1.2px solid var(--ink); border-radius: 5px; background: var(--lavender-tint); }
#message { margin: -6px 0 12px; min-height: 16px; color: #333; white-space: pre-wrap; }
#message.error { color: #8a2240; }
.progress { height: 12px; border: 1.2px solid var(--ink); border-radius: 5px; overflow: hidden; margin-top: 6px; background: #fff; }
.progress > div { height: 100%; width: 0; background: var(--lavender); transition: width 0.4s; }
.progress.busy > div { width: 100%; background: repeating-linear-gradient(45deg, var(--lavender-tint) 0 8px, var(--lavender) 8px 16px); }
main { display: grid; grid-template-columns: 430px 1fr; gap: 18px; align-items: start; }
main.watch { grid-template-columns: 1fr; }
main.watch #controls, main.watch #episode-card { display: none; }
#controls { display: flex; flex-direction: column; gap: 14px; }
#live { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.row { display: flex; gap: 6px; align-items: center; margin: 5px 0; }
.row > input, .row > select { flex: 1; min-width: 0; }
label.small { font-size: 11px; color: #444; min-width: 70px; }
textarea { width: 100%; min-height: 70px; resize: vertical; }
.goal { display: grid; grid-template-columns: 74px 1fr auto; gap: 8px; align-items: center; padding: 6px 0;
        border-top: 1px dashed var(--grid); }
.goal img, .goal .noimg { width: 74px; height: 50px; object-fit: cover; }
.goal .noimg { display: flex; align-items: center; justify-content: center; font-size: 10px; border: 1.2px dashed var(--ink); border-radius: 4px; }
.goal .src { font-size: 10px; color: #555; }
.goal .ops button { padding: 2px 6px; box-shadow: 1px 1px 0 var(--ink); }
.buttons { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
.buttons button { flex: 1; }
details summary { cursor: pointer; font-weight: 600; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; margin-top: 8px; }
.grid2 label { display: flex; flex-direction: column; font-size: 11px; gap: 2px; }
#cameras { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px; }
#cameras figure { margin: 0; }
#cameras img { width: 100%; display: block; }
#cameras figcaption { font-size: 11px; margin-top: 3px; }
#budget { display: flex; gap: 22px; flex-wrap: wrap; }
.meter { flex: 1; min-width: 180px; }
.meter .bar { height: 8px; border: 1.2px solid var(--ink); border-radius: 3px; margin-top: 3px; background: #fff; }
.meter .bar > div { height: 100%; background: var(--green); width: 0; }
#transcript { max-height: 640px; overflow-y: auto; }
.entry { border-top: 1px dashed var(--grid); padding: 6px 0; white-space: pre-wrap; word-break: break-word; }
.entry .who { font-size: 10px; text-transform: uppercase; letter-spacing: .06em; color: #555; }
.entry.reasoning { color: #555; font-size: 11px; }
.entry.code pre, .entry.result pre { margin: 3px 0 0; padding: 6px 8px; background: var(--green-tint); border-radius: 4px;
       white-space: pre-wrap; font: inherit; }
.entry.result pre { background: #f6f6f6; }
.entry .intent { margin: 3px 0 0; padding: 6px 8px; background: var(--lavender-tint); border-radius: 4px; }
.entry.result pre.err { background: var(--pink-tint); }
.entry.ep { background: var(--lavender-tint); padding: 6px 8px; border-radius: 4px; }
.entry .imgs { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }
.entry .imgs figure { margin: 0; font-size: 10px; }
.entry .imgs img { max-height: 150px; display: block; }
#chart-toggles { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
#charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; }
table { border-collapse: collapse; width: 100%; font-size: 11px; }
th, td { text-align: left; padding: 3px 6px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { font-weight: 600; border-bottom: 1.2px solid var(--ink); }
tr.mine td { background: var(--lavender-tint); }
.v-success { color: var(--green); font-weight: 600; }
.v-failure { color: #a0405a; font-weight: 600; }
.scroll { max-height: 280px; overflow-y: auto; }
.hidden { display: none !important; }
#calib-img { width: 100%; display: block; cursor: crosshair; margin: 6px 0; }
#slot { margin-left: 8px; }
</style>
</head>
<body>
<header>
  <h1>agent evaluation</h1>
  <div class="health">
    <span title="harness" id="h-harness"><span class="dot"></span> harness</span>
    <span title="model" id="h-endpoint"><span class="dot"></span> model</span>
  </div>
  <select id="slot" class="hidden"></select>
  <span id="phase">…</span>
</header>
<div id="message"></div>
<main id="main">
<section id="controls">
  <div class="card">
    <h2>Servers</h2>
    <div class="row"><label class="small">harness</label><select id="harness-sel"></select>
      <input id="harness" class="hidden" placeholder="host:port">
      <button id="connect">Connect</button></div>
    <div class="row"><label class="small">model</label>
      <select id="backend"><option value="llama">llama.cpp</option><option value="openrouter">OpenRouter</option>
        <option value="claude">Claude Code</option></select></div>
    <div class="row"><label class="small">endpoint</label><select id="endpoint-sel"></select>
      <input id="endpoint" class="hidden" placeholder="http://host:port/v1"></div>
    <div class="row"><label class="small">name</label><select id="model-sel"></select>
      <input id="model" class="hidden" placeholder="model name"></div>
    <div id="robot" class="note"></div>
  </div>
  <div class="card">
    <h2>Dataset</h2>
    <div class="row"><select id="repo-sel"></select><input id="repo" class="hidden" placeholder="local/agent_real">
      <button id="open">Open</button></div>
    <div id="dataset-line" class="note">no dataset open</div>
  </div>
  <div class="card">
    <h2>Directive</h2>
    <div class="row"><select id="recent-directives"><option value="">recent directives…</option></select></div>
    <textarea id="directive" placeholder="the task, in words"></textarea>
  </div>
  <div class="card">
    <h2>Goal images</h2>
    <div class="row"><select id="recent-goals"><option value="">recent goal images…</option></select></div>
    <div id="goals"><div class="note">none: the directive alone</div></div>
    <div class="row">
      <select id="goal-camera"></select><button id="capture">Capture</button>
      <button id="render" class="quiet hidden">Render</button>
      <button id="upload" class="quiet">Upload</button><input id="file" type="file" accept="image/*" class="hidden">
    </div>
    <div class="row" id="pose-row"><button id="pose" class="quiet">Pose by hand</button>
      <button id="home" class="quiet">Home</button><button id="calibrate" class="quiet hidden">Calibrate camera</button>
      <button id="lens" class="quiet hidden">Calibrate lens</button>
      <span class="note" id="pose-note"></span></div>
  </div>
</section>
<section id="live">
  <div class="card hidden" id="calib-card">
    <h2>Camera calibration</h2>
    <div class="note">Close the gripper and pose the arm, take a frame, and click the point between the fingertips.
      Repeat at 6 or more poses spread over the workspace and its heights, then solve: in any new frame the pink
      cross should sit between the fingertips. Save keeps the pose on the harness, which uses it at once.</div>
    <div class="row"><select id="calib-camera"></select><button id="calib-take">Take frame</button>
      <button id="calib-undo" class="quiet">Undo</button><button id="calib-solve" class="quiet">Solve</button>
      <button id="calib-save" class="primary">Save</button></div>
    <img id="calib-img" class="hidden" alt="calibration frame">
    <div class="note" id="calib-status"></div>
  </div>
  <div class="card hidden" id="lens-card">
    <h2>Lens calibration</h2>
    <div class="note">For depth. Show board opens a ChArUco board in a new window: put it full screen on this laptop.
      Start, then hold the screen up to the camera 0.4 to 0.9 m away, still for a moment at each spot, and move and tilt
      it (up to about 30 degrees) until the count and coverage are met: reach the image's edges and corners. Fit, check
      the row error is well under the factory one, and Save: depth uses it at once. Then calibrate the camera again.</div>
    <div class="row"><select id="lens-camera"></select><button id="lens-board" class="quiet">Show board</button>
      <button id="lens-start">Start</button><button id="lens-fit" class="quiet">Fit</button>
      <button id="lens-save" class="primary">Save</button><button id="lens-stop" class="quiet">Stop</button></div>
    <div class="note" id="lens-status"></div>
  </div>
  <div class="card" id="episode-card">
    <h2>Episode</h2>
    <div class="buttons" id="b-idle"><button id="start" class="primary">Start episode</button></div>
    <div class="buttons hidden" id="b-running"><button id="abort" class="danger">Abort</button></div>
    <div class="hidden" id="b-verdict"><div>Did the scene reach the goal?</div>
      <div class="buttons"><button data-v="success" class="primary">Success</button><button data-v="fail" class="danger">Fail</button>
        <button data-v="skip" class="quiet">Skip</button></div></div>
    <div class="hidden" id="b-saving"><div id="saving-text">Saving the episode…</div>
      <div class="progress" id="saving-progress"><div id="saving-bar"></div></div></div>
    <div class="hidden" id="b-abort"><div>Aborted. Keep it?</div>
      <div class="buttons"><button data-v="fail" class="danger">Save as failure</button>
        <button data-v="discard" class="quiet">Discard</button><button data-v="skip" class="quiet">Save, no verdict</button></div></div>
    <div style="margin-top:10px"><label><input id="a-judge" type="checkbox"> the model judges each episode</label></div>
    <div><label><input id="a-ask" type="checkbox"> ask me for the verdict</label>
      <span class="note">off: episodes run one after another by themselves until you abort</span></div>
    <details style="margin-top:12px"><summary>Advanced</summary>
      <div class="grid2">
        <label>context budget (tokens)<input id="a-token_budget" type="number"></label>
        <label>max turns<input id="a-max_turns" type="number"></label>
        <label>Maximum text-only replies in a row<input id="a-max_text_only" type="number"></label>
        <label>max reply tokens<input id="a-max_reply_tokens" type="number"></label>
      </div>
      <label class="small" style="display:block;margin-top:6px">sampling (JSON)<input id="a-sampling" style="width:100%"></label>
      <div class="note" style="margin-top:4px">reasoning effort is always low</div>
    </details>
  </div>
  <div class="card"><h2>Cameras</h2><div id="cameras"><div class="note">not connected</div></div></div>
  <div class="card" id="budget-card">
    <div id="budget">
      <div class="meter"><span id="m-turn">turn –</span><div class="bar"><div id="m-turn-bar"></div></div></div>
      <div class="meter"><span id="m-ctx">context –</span><div class="bar"><div id="m-ctx-bar"></div></div></div>
      <div><span id="m-time">–</span></div>
    </div>
  </div>
  <div class="card"><h2>Transcript</h2><div id="transcript"><div class="note">waiting for an episode</div></div></div>
  <div class="card"><h2>This session</h2><div class="scroll"><table id="history"></table></div></div>
  <div class="card"><h2>Dataset</h2><div id="dataset-summary" class="note"></div><div class="scroll"><table id="episodes"></table></div></div>
  <div class="card"><h2>State</h2><div id="chart-toggles"></div><div id="charts"></div></div>
</section>
</main>
<script>
const WATCH_ONLY = __WATCH_ONLY__;
const SERIES = __SERIES__;
const AXIS = __AXIS__;
const CHART_SECONDS = 30;
const $ = id => document.getElementById(id);
let S = null, slot = 0, filled = false, camerasShown = "", goalSig = "";

function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
function say(text, error) { const m = $("message"); m.textContent = text || ""; m.className = error ? "error" : ""; }

async function post(name, body) {
  try {
    const res = await fetch("/api/" + name, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
    const out = await res.json();
    if (!out.ok) { say(out.error, true); return null; }
    say("");
    await refresh();
    return out.result ?? true;
  } catch (e) { say(String(e), true); return null; }
}


// A dropdown of known values, its last entry "new…" showing a text box for one not listed.
const NEW = "\u0000new";
function combo(name, values, current) {
  const sel = $(name + "-sel"), box = $(name);
  values = [...new Set(values.filter(Boolean))];
  const prev = sel.value, sig = JSON.stringify(values);
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    sel.replaceChildren(...values.map(v => { const o = el("option", null, v); o.value = v; return o; }),
                        Object.assign(el("option", null, "new…"), {value: NEW}));
  }
  if (current === undefined) {
    sel.value = prev === NEW || values.includes(prev) ? prev : (values[0] ?? NEW);
  } else {
    sel.value = current && values.includes(current) ? current : (current || !values.length ? NEW : values[0]);
    if (sel.value === NEW) box.value = current || "";
  }
  box.classList.toggle("hidden", sel.value !== NEW);
}
function val(name) { const sel = $(name + "-sel"); return (sel.value === NEW ? $(name).value : sel.value || "").trim(); }
function onCombo(name, then) {
  $(name + "-sel").onchange = () => {
    const isNew = $(name + "-sel").value === NEW;
    $(name).classList.toggle("hidden", !isNew);
    if (isNew) { $(name).value = ""; $(name).focus(); } else if (then) then();
  };
  if (then) $(name).onchange = () => { if ($(name).value.trim()) then(); };
}

function recent(kind) { return (S.settings.recent[kind] || []); }

function modelFields(backend, fromSettings) {
  const last = S.settings.last;
  const endpoints = [...recent("endpoint." + backend), S.defaults.endpoint[backend]];
  const models = [...recent("model." + backend), S.defaults.model[backend]];
  combo("endpoint", endpoints, fromSettings ? (last["endpoint." + backend] || S.defaults.endpoint[backend]) : undefined);
  combo("model", models, fromSettings ? (last["model." + backend] || S.defaults.model[backend]) : undefined);
  $("endpoint-sel").disabled = $("endpoint").disabled = backend === "claude";
}

function repoIds() { return [...(S.repo_ids.recent || []), ...(S.repo_ids.harness || [])]; }

function fillOnce() {
  if (filled) return;
  filled = true;
  const last = S.settings.last, adv = S.settings.advanced;
  combo("harness", recent("harness"), S.harness || last.harness || "");
  $("backend").value = last.backend || "llama";
  modelFields($("backend").value, true);
  $("directive").value = last.directive || "";
  combo("repo", repoIds(), (S.dataset && S.dataset.repo_id) || last.repo_id || "");
  for (const k of ["token_budget", "max_turns", "max_text_only", "max_reply_tokens"]) $("a-" + k).value = adv[k];
  for (const k of ["judge", "ask"]) $("a-" + k).checked = adv[k];
  $("a-sampling").value = JSON.stringify(adv.sampling);
}

function advanced() {
  const out = {};
  for (const k of ["token_budget", "max_turns", "max_text_only", "max_reply_tokens"]) out[k] = Number($("a-" + k).value);
  for (const k of ["judge", "ask"]) out[k] = $("a-" + k).checked;
  try { out.sampling = JSON.parse($("a-sampling").value || "{}"); } catch (e) { say("sampling is not JSON", true); throw e; }
  return out;
}

function render() {
  const about = S.about || {}, provides = about.provides || [], phase = S.phase;
  $("main").className = WATCH_ONLY ? "watch" : "";
  $("phase").textContent = {disconnected: "not connected", idle: "ready", running: "running", aborting: "aborting…",
    verdict: "waiting for the verdict", saving: "saving the episode…", abort_choice: "aborted", busy: "an episode is running elsewhere", watching: "watching"}[phase] || phase;
  if (S.message && !$("message").classList.contains("error")) say(S.message);
  for (const k of ["harness", "endpoint"]) {
    const [ok, note] = S.health[k] || [false, ""];
    const dot = $("h-" + k); dot.title = note || ""; dot.querySelector(".dot").className = "dot " + (ok ? "ok" : "bad");
  }
  if (WATCH_ONLY && S.slots.length > 1) {
    const sel = $("slot"); sel.classList.remove("hidden");
    if (sel.options.length !== S.slots.length) { sel.replaceChildren(...S.slots.map((n, i) => { const o = el("option", null, n); o.value = i; return o; })); }
    S.slots.forEach((n, i) => { if (sel.options[i].textContent !== n) sel.options[i].textContent = n; });
  }
  if (WATCH_ONLY) return;
  fillOnce();
  combo("harness", recent("harness"));
  combo("repo", repoIds());
  const rd = $("recent-directives");
  if (rd.options.length - 1 !== recent("directive").length) {
    rd.replaceChildren(el("option", null, "recent directives…"), ...recent("directive").map(d => { const o = el("option", null, d.length > 70 ? d.slice(0, 70) + "…" : d); o.value = d; return o; }));
  }
  $("robot").textContent = S.about ? `${about.robot}: ${about.cameras.length} cameras, ${about.state_names.length} state values, judge ${about.judge || "none"}` : "";
  const ds = S.dataset;
  $("dataset-line").textContent = ds ? `${ds.repo_id}: ${ds.episodes} episodes, ${ds.frames} frames, ${ds.fps} fps` : (about.record === false ? "this harness records nothing" : "no dataset open");
  const cams = (about.cameras || []).join(",");
  if ($("goal-camera").dataset.sig !== cams) {
    $("goal-camera").dataset.sig = cams;
    $("goal-camera").replaceChildren(...(about.cameras || []).map(c => { const o = el("option", null, c); o.value = c; return o; }));
  }
  const renders = provides.filter(p => p.startsWith("privileged.goal_image.")).map(p => p.slice("privileged.goal_image.".length));
  $("render").classList.toggle("hidden", !renders.length);
  $("pose").classList.toggle("hidden", !provides.includes("control.compliant"));
  $("pose").textContent = about.compliant ? "Hold the arm again" : "Pose by hand";
  $("pose").className = about.compliant ? "danger" : "quiet";
  $("pose-note").textContent = about.compliant ? "the arm is limp: move it, then hold it" : "";
  const calibratable = about.calibratable || [];
  $("calibrate").classList.toggle("hidden", !calibratable.length);
  if (!calibratable.length || ["running", "aborting", "busy"].includes(phase)) $("calib-card").classList.add("hidden");
  if ($("calib-camera").dataset.sig !== calibratable.join(",")) {
    $("calib-camera").dataset.sig = calibratable.join(",");
    $("calib-camera").replaceChildren(...calibratable.map(c => { const o = el("option", null, c); o.value = c; return o; }));
  }
  const lensable = about.lens_calibratable || [];
  $("lens").classList.toggle("hidden", !lensable.length);
  if (!lensable.length || ["running", "aborting", "busy"].includes(phase)) $("lens-card").classList.add("hidden");
  if ($("lens-camera").dataset.sig !== lensable.join(",")) {
    $("lens-camera").dataset.sig = lensable.join(",");
    $("lens-camera").replaceChildren(...lensable.map(c => { const o = el("option", null, c); o.value = c; return o; }));
  }
  const rg = $("recent-goals"), sets = S.goal_sets || [];
  if (rg.dataset.sig !== JSON.stringify(sets)) {
    rg.dataset.sig = JSON.stringify(sets);
    rg.replaceChildren(el("option", null, sets.length ? "recent goal images…" : "no saved goal images yet"),
      ...sets.map(g => { const o = el("option", null, g.label.length > 110 ? g.label.slice(0, 110) + "…" : g.label); o.value = g.key; return o; }));
  }
  renderGoals();
  const idle = phase === "idle";
  for (const id of ["connect", "open", "recent-goals", "capture", "render", "upload", "pose", "home", "calibrate", "calib-take", "calib-undo", "calib-solve", "calib-save", "lens", "lens-start", "lens-fit", "lens-save", "lens-stop"]) $(id).disabled = !(idle || (id === "connect" && phase === "disconnected"));
  $("start").disabled = !idle;
  $("start").textContent = S.history.length ? "Next episode" : "Start episode";
  $("b-idle").classList.toggle("hidden", !(idle || phase === "disconnected" || phase === "busy"));
  $("b-running").classList.toggle("hidden", !(phase === "running" || phase === "aborting"));
  $("abort").disabled = phase !== "running";
  $("b-verdict").classList.toggle("hidden", phase !== "verdict");
  $("b-abort").classList.toggle("hidden", phase !== "abort_choice");
  renderSaving(phase, about.saving);
  renderHistory();
  renderDataset();
  renderBudget();
}

// The harness's save of the ended episode: LeRobot embeds every frame's images in a datasets
// Map, a minute or more for a long episode. Its progress comes through the watcher's `saving` flag.
function renderSaving(phase, sv) {
  $("b-saving").classList.toggle("hidden", phase !== "saving" && !sv);
  if (phase !== "saving" && !sv) return;
  const known = sv && sv.total && sv.n != null;
  if (!sv && S.current && S.current.judging) {
    $("saving-progress").classList.add("busy");
    $("saving-text").textContent = "The judge is reading the episode…";
    return;
  }
  $("saving-progress").classList.toggle("busy", !known);
  if (!known) {
    $("saving-text").textContent = sv ? `Saving the episode: ${sv.desc}…` : "Saving the episode…";
    return;
  }
  const frac = Math.min(1, sv.n / sv.total), rate = sv.elapsed_s > 0 ? sv.n / sv.elapsed_s : 0;
  const left = rate > 0 ? Math.round((sv.total - sv.n) / rate) : null;
  $("saving-bar").style.width = (100 * frac).toFixed(1) + "%";
  $("saving-text").textContent = `Saving the episode: ${sv.desc} ${Math.round(100 * frac)}%, ` +
    `${sv.n.toLocaleString()} / ${sv.total.toLocaleString()} frames` + (left != null ? `, ~${left} s left` : "");
}

function renderGoals() {
  const sig = JSON.stringify(S.goals.map(g => [g.id, g.tag]));
  if (sig === goalSig) return;
  goalSig = sig;
  const box = $("goals"); box.replaceChildren();
  if (!S.goals.length) { box.appendChild(el("div", "note", "none: the directive alone")); return; }
  S.goals.forEach((g, i) => {
    const row = el("div", "goal");
    if (g.src) { const img = el("img"); img.src = g.src; row.appendChild(img); } else row.appendChild(el("div", "noimg", "rendered at start"));
    const mid = el("div");
    const tag = el("input"); tag.value = g.tag; tag.style.width = "100%";
    tag.onchange = () => saveGoals({[g.id]: tag.value});
    mid.append(tag, el("div", "src", `goal ${i + 1} · ${g.source}`));
    const ops = el("div", "ops");
    const mk = (t, f) => { const b = el("button", "quiet", t); b.onclick = f; ops.appendChild(b); };
    mk("↑", () => move(i, -1)); mk("↓", () => move(i, 1)); mk("✕", () => remove(i));
    row.append(mid, ops); box.appendChild(row);
  });
}

function saveGoals(tags, order) { return post("goals", {order: order || S.goals.map(g => g.id), tags: tags || {}}); }
function move(i, d) { const ids = S.goals.map(g => g.id); const j = i + d; if (j < 0 || j >= ids.length) return; [ids[i], ids[j]] = [ids[j], ids[i]]; saveGoals({}, ids); }
function remove(i) { saveGoals({}, S.goals.map(g => g.id).filter((_, k) => k !== i)); }

function verdictClass(v) { return v && v.startsWith("success") ? "v-success" : (v && v.startsWith("fail") ? "v-failure" : ""); }

function renderHistory() {
  const t = $("history");
  const sig = JSON.stringify(S.history);
  if (t.dataset.sig === sig) return;
  t.dataset.sig = sig;
  t.replaceChildren();
  const head = el("tr"); for (const h of ["#", "episode", "verdict", "judge", "ended", "turns", "context", "time", "model", "directive"]) head.appendChild(el("th", null, h));
  t.appendChild(head);
  S.history.forEach((h, i) => {
    const r = el("tr");
    const cells = [i + 1, h.episode_index ?? "–", h.verdict, h.judge ?? "–", h.end, h.turns ?? "–", h.context ?? "–", h.wall_s != null ? h.wall_s + " s" : "–", h.model, h.directive];
    cells.forEach((c, k) => { const td = el("td", k === 2 ? verdictClass(h.verdict) : k === 3 ? verdictClass(h.judge) : null, String(c ?? "")); r.appendChild(td); });
    t.appendChild(r);
  });
  if (!S.history.length) { const r = el("tr"); r.appendChild(el("td", "note", "no episodes yet")); t.appendChild(r); }
}

function renderDataset() {
  const ds = S.dataset, t = $("episodes");
  const sig = JSON.stringify(ds && ds.episode_list);
  if (t.dataset.sig === sig) return;
  t.dataset.sig = sig;
  t.replaceChildren();
  if (!ds) { $("dataset-summary").textContent = "no dataset open"; return; }
  const eps = ds.episode_list || [];
  const judged = eps.filter(e => e.verdict === true || e.verdict === false), wins = judged.filter(e => e.verdict === true).length;
  const mine = eps.filter(e => e.session);
  const mineJudged = mine.filter(e => e.verdict === true || e.verdict === false), mineWins = mineJudged.filter(e => e.verdict === true).length;
  $("dataset-summary").textContent = `${ds.repo_id}: ${eps.length} episodes, ${ds.frames} frames; success ${wins}/${judged.length} judged` +
    (mine.length ? ` · this session (tinted) ${mineWins}/${mineJudged.length}` : "");
  const head = el("tr"); for (const h of ["episode", "verdict", "frames", "player", "task"]) head.appendChild(el("th", null, h));
  t.appendChild(head);
  for (const e of [...eps].reverse()) {
    const r = el("tr", e.session ? "mine" : null);
    const v = e.verdict === true ? "success" : e.verdict === false ? "failure" : "–";
    const player = e.player ? [e.player.backend, e.player.model].filter(Boolean).join("/") : "–";
    [e.index, v, e.frames, player, e.task].forEach((c, k) => r.appendChild(el("td", k === 1 ? verdictClass(v) : null, String(c ?? ""))));
    t.appendChild(r);
  }
}

function renderBudget() {
  const c = S.current, adv = (c && c.advanced) || S.settings.advanced;
  const turn = lastTurn.turn, ctx = lastTurn.context;
  $("m-turn").textContent = turn ? `turn ${turn} of at most ${adv.max_turns}` : "turn –";
  $("m-turn-bar").style.width = turn ? Math.min(100, 100 * turn / adv.max_turns) + "%" : "0";
  $("m-ctx").textContent = ctx ? `context ${ctx.toLocaleString()} of at most ${Number(adv.token_budget).toLocaleString()} tokens` : "context –";
  $("m-ctx-bar").style.width = ctx ? Math.min(100, 100 * ctx / adv.token_budget) + "%" : "0";
  $("m-time").textContent = c ? `${c.elapsed_s} s · ${c.backend}/${c.model}` : "";
}

// transcript
let wGen = null, wCursor = 0, streamBox = null, lastTurn = {turn: 0, context: 0};

function images(list) {
  const box = el("div", "imgs");
  for (const im of list || []) { const f = el("figure"); const img = el("img"); img.src = im.src; f.append(img, el("figcaption", null, im.label)); box.appendChild(f); }
  return box;
}

function addEntry(e) {
  const T = $("transcript");
  if (T.firstChild && T.firstChild.classList && T.firstChild.classList.contains("note")) T.replaceChildren();
  const stick = T.scrollHeight - T.scrollTop - T.clientHeight < 40;
  const dropStream = () => { if (streamBox) { streamBox.remove(); streamBox = null; } };
  let node = null;
  if (e.kind === "start") {
    lastTurn = {turn: 0, context: 0};
    node = el("div", "entry ep", `episode ${e.episode_index} started${e.seed != null ? " (seed " + e.seed + ")" : ""}\n${e.directive}`);
    node.appendChild(images(e.images));
  } else if (e.kind === "turn") {
    dropStream();
  } else if (e.kind === "restart") {
    dropStream();
  } else if (e.kind === "delta") {
    if (!streamBox) { streamBox = el("div", "entry"); streamBox.appendChild(el("div", "who", "streaming")); T.appendChild(streamBox); }
    let last = streamBox.lastChild;
    if (!last || last.dataset.style !== e.style) {
      last = el(e.style === "code" ? "pre" : "div", e.style === "reasoning" || e.style === "intent" ? e.style : null); last.dataset.style = e.style; streamBox.appendChild(last);
    }
    last.textContent += e.text;
  } else if (e.kind === "message") {
    dropStream();
    node = el("div", "entry");
    node.appendChild(el("div", "who", e.role));
    if (e.reasoning) node.appendChild(el("div", "reasoning", e.reasoning));
    if (e.content) node.appendChild(el("div", null, e.content));
  } else if (e.kind === "code") {
    dropStream();
    node = el("div", "entry code"); node.appendChild(el("div", "who", "code"));
    if (e.intent) node.appendChild(el("div", "intent", e.intent));
    node.appendChild(el("pre", null, e.code));
  } else if (e.kind === "result") {
    node = el("div", "entry result"); node.appendChild(el("div", "who", "result"));
    if (e.output) node.appendChild(el("pre", null, e.output));
    if (e.error) node.appendChild(el("pre", "err", e.error));
    if (e.status) node.appendChild(el("pre", null, e.status));
    node.appendChild(images(e.images));
    const m = /turn (\d+) of at most \d+(?:.*?context ([\d,]+) of)?/.exec(e.status || "");
    if (m) lastTurn = {turn: Number(m[1]), context: m[2] ? Number(m[2].replace(/,/g, "")) : lastTurn.context};
  } else if (e.kind === "end") {
    node = el("div", "entry ep", `episode ended: claimed ${e.success == null ? "–" : e.success ? "success" : "failure"}` +
      (e.summary ? `\n${e.summary}` : "") + (e.robot_verdict != null ? `\nrobot's verdict: ${e.robot_verdict ? "success" : "failure"}` : ""));
  } else if (e.kind === "judgement") {
    node = el("div", "entry ep", `the judge: ${e.verdict}\n${e.why}` + (e.feedback || []).map(f => `\n\ncall ${f.call}: ${f.feedback}`).join(""));
  } else if (e.kind === "saved") {
    node = el("div", "entry ep", `saved as episode ${e.episode_index}: ${e.verdict == null ? "no verdict" : e.verdict ? "success" : "failure"}`);
  } else if (e.kind === "discarded") {
    node = el("div", "entry ep", "discarded");
  }
  if (node) T.appendChild(node);
  if (stick) T.scrollTop = T.scrollHeight;
}

// state charts, grouped by the name's suffix
const samples = []; let since = 0;
const charts = new Map();
const hidden = new Set(JSON.parse(localStorage.getItem("agent-gui-hidden-charts") || "[]"));

function groupOf(name) { const i = name.lastIndexOf("."); return i < 0 ? "state" : name.slice(i + 1); }

function drawCharts() {
  if (!samples.length) return;
  const now = samples[samples.length - 1][0];
  while (samples.length && now - samples[0][0] > CHART_SECONDS) samples.shift();
  const names = Object.keys(samples[samples.length - 1][1]);
  const groups = new Map();
  for (const n of names) { const g = groupOf(n); if (!groups.has(g)) groups.set(g, []); groups.get(g).push(n); }
  const toggles = $("chart-toggles");
  if (toggles.dataset.sig !== [...groups.keys()].join(",")) {
    toggles.dataset.sig = [...groups.keys()].join(",");
    toggles.replaceChildren();
    for (const g of groups.keys()) {
      const lab = el("label"); const cb = el("input"); cb.type = "checkbox"; cb.checked = !hidden.has(g);
      cb.onchange = () => { cb.checked ? hidden.delete(g) : hidden.add(g); localStorage.setItem("agent-gui-hidden-charts", JSON.stringify([...hidden])); drawCharts(); };
      lab.append(cb, " " + g); toggles.appendChild(lab);
    }
  }
  const xs = samples.map(s => s[0] - now);
  for (const [g, members] of groups) {
    let c = charts.get(g);
    if (hidden.has(g)) { if (c) c.box.classList.add("hidden"); continue; }
    const sig = members.join(",");
    if (!c || c.sig !== sig) {
      if (c) { c.plot.destroy(); c.box.remove(); }
      const box = el("div", "chart"); $("charts").appendChild(box);
      const opts = {title: g, width: Math.max(300, box.clientWidth - 16), height: 220, cursor: {y: false}, legend: {live: true},
        scales: {x: {time: false}},
        series: [{value: (u, v) => v == null ? "--" : v.toFixed(1) + " s"},
          ...members.map((m, i) => { const [stroke, dash] = SERIES[i % SERIES.length]; const s = {label: m.slice(0, m.length - g.length - 1) || m, stroke, width: 1.6, value: (u, v) => v == null ? "--" : v.toFixed(3)}; if (dash) s.dash = dash; return s; })],
        axes: [Object.assign({}, AXIS), Object.assign({}, AXIS, {size: 60})]};
      c = {box, sig, plot: new uPlot(opts, [[]], box)};
      charts.set(g, c);
    }
    c.box.classList.remove("hidden");
    c.plot.setData([xs, ...members.map(m => samples.map(s => s[1][m] ?? null))]);
  }
}
window.addEventListener("resize", () => { for (const c of charts.values()) c.plot.setSize({width: Math.max(300, c.box.clientWidth - 16), height: 220}); });

// cameras
function renderCameras(list) {
  const sig = list.join(",") + "@" + slot;
  if (sig === camerasShown) return;
  camerasShown = sig;
  const box = $("cameras"); box.replaceChildren();
  if (!list.length) { box.appendChild(el("div", "note", "no frames")); return; }
  for (const cam of list) {
    const f = el("figure"); const img = el("img"); img.alt = cam;
    const load = () => { if (!document.body.contains(img)) return; img.src = `/api/frame?slot=${slot}&camera=${encodeURIComponent(cam)}&t=${Date.now()}`; };
    img.onload = () => setTimeout(load, 80); img.onerror = () => setTimeout(load, 1000);
    f.append(img, el("figcaption", null, cam)); box.appendChild(f); load();
  }
}

async function watch() {
  try {
    const q = `slot=${slot}&cursor=${wCursor}&since=${since}` + (wGen != null ? `&generation=${wGen}` : "");
    const w = await (await fetch("/api/watch?" + q, {cache: "no-store"})).json();
    if (w.reset) { $("transcript").replaceChildren(); streamBox = null; }
    for (const e of w.entries || []) addEntry(e);
    wGen = w.generation; wCursor = w.cursor ?? wCursor;
    for (const s of w.samples || []) { samples.push(s); since = s[0]; }
    renderCameras(w.cameras || []);
    drawCharts();
    if (WATCH_ONLY && w.error) say(w.error, true); else if (WATCH_ONLY) say(w.flags && w.flags.repo_id ? `recording into ${w.flags.repo_id}` : "");
  } catch (e) { /* the next poll tries again */ }
  setTimeout(watch, 300);
}

async function refresh() {
  try { S = await (await fetch("/api/state", {cache: "no-store"})).json(); render(); } catch (e) { $("phase").textContent = "GUI server gone"; }
}

// controls
$("connect").onclick = async () => { say("connecting…"); if (await post("connect", {harness: val("harness")})) { say(""); wGen = null; wCursor = 0; camerasShown = ""; filled = false; refresh(); } };
$("backend").onchange = () => { modelFields($("backend").value, true); saveModel(); };
const saveModel = async () => {
  if (await post("model", {backend: $("backend").value, endpoint: val("endpoint"), model: val("model")})) modelFields($("backend").value, true);
};
onCombo("endpoint", saveModel); onCombo("model", saveModel); onCombo("repo"); onCombo("harness");
$("open").onclick = async () => {
  const info = await post("dataset", {repo_id: val("repo")});
  if (info) { say(""); combo("repo", repoIds(), info.repo_id); }
};
$("recent-directives").onchange = e => { if (e.target.value) $("directive").value = e.target.value; e.target.selectedIndex = 0; };
$("recent-goals").onchange = e => { const key = e.target.value; e.target.selectedIndex = 0; if (key) post("goal_set", {key}); };
$("capture").onclick = () => post("capture", {camera: $("goal-camera").value});
$("render").onclick = () => {
  const renders = (S.about.provides || []).filter(p => p.startsWith("privileged.goal_image.")).map(p => p.slice(22));
  const cam = renders.includes($("goal-camera").value) ? $("goal-camera").value : renders[0];
  post("render", {camera: cam});
};
$("upload").onclick = () => $("file").click();
$("file").onchange = () => {
  const file = $("file").files[0]; if (!file) return;
  const reader = new FileReader();
  reader.onload = () => { post("upload", {name: file.name, data: reader.result}); $("file").value = ""; };
  reader.readAsDataURL(file);
};
$("pose").onclick = () => post("pose", {on: !S.about.compliant});
$("home").onclick = async () => { say("homing…"); if (await post("home")) say(""); };
async function calib(op, extra) {
  const out = await post("calibrate", {op, camera: $("calib-camera").value, ...(extra || {})});
  if (!out) return;
  $("calib-img").classList.toggle("hidden", !out.src);
  if (out.src) $("calib-img").src = out.src;
  $("calib-status").textContent = out.status;
  if (out.message) say(out.message);
}
$("calibrate").onclick = () => { if ($("calib-card").classList.toggle("hidden")) return; calib("status"); };
$("calib-camera").onchange = () => calib("status");
$("calib-take").onclick = () => calib("take");
$("calib-undo").onclick = () => calib("undo");
$("calib-solve").onclick = () => calib("solve");
$("calib-save").onclick = () => calib("save");
$("calib-img").onclick = e => {
  const im = e.target;
  calib("click", {u: e.offsetX * im.naturalWidth / im.clientWidth, v: e.offsetY * im.naturalHeight / im.clientHeight});
};
function lensText(st) {
  if (!st || !st.camera) return "not started";
  let text = `${st.camera}: ${st.pairs}/${st.target} pairs, coverage ${Math.round(100 * st.coverage)}%` +
    (st.running ? ` - ${st.message}` : (st.done ? " - enough: fit it" : " - stopped")) +
    (st.missing && st.missing.length && !st.fit ? `; still needed near: ${st.missing.join(", ")}` : "") +
    ` (square ${st.square_mm} mm)`;
  if (st.fit && st.fit.fov_deg) {
    const f = st.fit;
    text += ` | fit: ${f.views} views (${f.dropped} dropped), rms ${f.rms} px, field of view ${f.fov_deg[0]} x ${f.fov_deg[1]} deg`;
  } else if (st.fit) {
    const f = st.fit, rows = f.row_error;
    text += ` | fit: ${f.pairs} pairs (${f.dropped} dropped), stereo rms ${f.rms} px, baseline ${f.baseline_mm} mm, ` +
      `rectified row error median/p90 ${rows.fit[0]}/${rows.fit[1]} px` + (rows.start ? ` (current calibration ${rows.start[0]}/${rows.start[1]} px)` : "");
  }
  if (st.saved) text += ` | saved to ${st.saved}`;
  return text;
}
let lensTimer = null;
async function lens(op) {
  const out = await post("lens", {op, camera: $("lens-camera").value, screen_width: screen.width});
  if (!out) return;
  $("lens-status").textContent = lensText(out);
  clearInterval(lensTimer); lensTimer = null;
  if (out.running) lensTimer = setInterval(async () => {
    const st = await post("lens", {op: "status"});
    if (st) $("lens-status").textContent = lensText(st);
    if (!st || !st.running) { clearInterval(lensTimer); lensTimer = null; }
  }, 1000);
}
$("lens").onclick = () => { if ($("lens-card").classList.toggle("hidden")) return; lens("status"); };
$("lens-board").onclick = () => window.open("/board", "charuco", "popup");
$("lens-start").onclick = () => lens("start");
$("lens-fit").onclick = () => { say("fitting…"); lens("fit"); };
$("lens-save").onclick = () => lens("save");
$("lens-stop").onclick = () => lens("stop");
$("start").onclick = async () => {
  let adv; try { adv = advanced(); } catch (e) { return; }
  say("");
  await post("start", {directive: $("directive").value, backend: $("backend").value, endpoint: val("endpoint"),
                       model: val("model"), advanced: adv});
};
$("abort").onclick = () => post("abort");
for (const b of document.querySelectorAll("#b-verdict button, #b-abort button")) b.onclick = () => post("verdict", {choice: b.dataset.v});
for (const k of ["token_budget", "max_turns", "max_text_only", "max_reply_tokens", "sampling", "judge", "ask"])
  $("a-" + k).onchange = () => { try { post("advanced", {advanced: advanced()}); } catch (e) {} };
$("slot").onchange = e => { slot = Number(e.target.value); wGen = null; wCursor = 0; since = 0; samples.length = 0; camerasShown = ""; };

refresh(); setInterval(refresh, 1000); watch();
</script>
</body>
</html>
"""


def page(watch_only=False):
    return (PAGE.replace("__CSS__", CSS).replace("__WATCH_ONLY__", json.dumps(bool(watch_only)))
            .replace("__SERIES__", json.dumps(SERIES)).replace("__AXIS__", json.dumps(AXIS)))


BOARD_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>ChArUco board</title><style>
html,body{margin:0;height:100%;background:#fff;overflow:hidden;font:14px Menlo,monospace}
#b{position:absolute;left:50%;top:4px;transform:translateX(-50%);width:@W@px;height:@H@px}
#s{position:absolute;bottom:2px;left:0;right:0;text-align:center;color:#333}
.bad{color:#c00!important;font-weight:bold}</style></head><body>
<img id="b" src="data:image/png;base64,@PNG@"><div id="s">click for full screen</div><script>
const s = document.getElementById("s");
document.body.onclick = () => document.documentElement.requestFullscreen();
async function tick() {
  const full = !!document.fullscreenElement, zoom = window.outerWidth / window.innerWidth;
  let text = full ? "" : "click for full screen  |  ";
  try {
    const out = await (await fetch("/api/lens", {method: "POST", headers: {"Content-Type": "application/json"},
                                                    body: JSON.stringify({op: "status"})})).json();
    const st = out.ok ? out.result : null;
    text += !st || !st.camera ? "press Start in the GUI's lens card" :
      `${st.pairs}/${st.target} pairs, coverage ${Math.round(100 * st.coverage)}%: ` +
      (st.running ? st.message : (st.done ? "enough: fit it in the GUI" : "stopped")) +
      (st.running && st.missing.length ? `; still needed near: ${st.missing.join(", ")}` : "");
  } catch (e) { text += "the GUI is not answering"; }
  const bad = full && Math.abs(zoom - 1) > 0.02;
  s.textContent = text + (bad ? "  |  BROWSER ZOOM IS NOT 100% (Cmd+0)" : "");
  s.className = bad ? "bad" : "";
}
setInterval(tick, 700); tick();
</script></body></html>"""


def board_page():
    """The full-screen ChArUco board for the lens card, drawn at charuco.SQUARE_CSS CSS pixels
    a square, with the capture's progress under it."""
    import base64

    from thesis.utils import charuco

    w, h = charuco.SQUARES[0] * charuco.SQUARE_CSS, charuco.SQUARES[1] * charuco.SQUARE_CSS
    return (BOARD_PAGE.replace("@W@", str(w)).replace("@H@", str(h))
            .replace("@PNG@", base64.b64encode(charuco.board_png(2)).decode()))
