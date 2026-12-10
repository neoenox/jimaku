"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, props = {}, ...kids) => {
  const node = document.createElement(tag);
  Object.assign(node, props);
  for (const kid of kids) {
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
};

const state = { jobId: null, timer: null, history: [], historySig: "" };

const fmtTime = (s) => {
  const t = Math.max(0, Math.floor(s));
  const m = Math.floor(t / 60);
  const sec = t % 60;
  return `${m}:${String(sec).padStart(2, "0")}`;
};

const fmtBytes = (n) => {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
};

// --- 初期化 ---------------------------------------------------------------

async function boot() {
  bindRanges();
  bindDrop();
  try {
    const health = await (await fetch("/api/health")).json();
    renderEnv(health);
    fillModels(health.models, health.defaults.model);
    fillStyles(health.styles);
    if (health.defaults.language) $("#language").value = health.defaults.language;
    if (health.defaults.burn) $("#burn_video").checked = true;
  } catch (err) {
    $("#env").textContent = "サーバーに接続できません";
    console.error(err);
  }
  refreshHistory();
  setInterval(refreshHistory, 5000);
}

function renderEnv(health) {
  const box = $("#env");
  box.replaceChildren();
  box.append("処理: ");
  box.append(el("b", {}, health.cuda ? `GPU (${health.compute_type})` : "CPU"));
  box.append(` ・ ffmpeg ${health.ffmpeg ? "OK" : "なし"}`);
}

function fillModels(models, selected) {
  const sel = $("#model");
  sel.replaceChildren();
  let target = null;
  for (const [key, id] of Object.entries(models)) {
    sel.append(el("option", { value: key }, `${key}  (${id.split("/").pop()})`));
    if (key === selected || id === selected) target = key;
  }
  // 挿入後に value を入れる (未接続の option に selected を立てると上書きされる)
  if (target) sel.value = target;
}

function fillStyles(styles) {
  const sel = $("#style");
  sel.replaceChildren();
  const labels = { standard: "標準", bold: "太字", cinema: "シネマ", box: "黒帯ボックス" };
  const order = ["standard", "bold", "cinema", "box"];
  const rank = (s) => {
    const i = order.indexOf(s);
    return i < 0 ? 99 : i;
  };
  const sorted = [...styles].sort((a, b) => rank(a) - rank(b));
  for (const s of sorted) {
    sel.append(el("option", { value: s }, labels[s] || s));
  }
  if (sorted.includes("standard")) sel.value = "standard";
}

function bindRanges() {
  const pairs = [
    ["max_line_width", "w-out", (v) => v],
    ["max_cps", "cps-out", (v) => v],
    ["min_duration", "min-out", (v) => Number(v).toFixed(1)],
  ];
  for (const [id, out, fmt] of pairs) {
    const input = $(`#${id}`);
    const label = $(`#${out}`);
    const sync = () => { label.textContent = fmt(input.value); };
    input.addEventListener("input", sync);
    sync();
  }
}

// --- ドラッグ&ドロップ ----------------------------------------------------

function bindDrop() {
  const drop = $("#drop");
  const input = $("#file");

  drop.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files[0]) start(input.files[0]);
  });

  for (const evt of ["dragenter", "dragover"]) {
    drop.addEventListener(evt, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    });
  }
  for (const evt of ["dragleave", "drop"]) {
    drop.addEventListener(evt, (e) => {
      e.preventDefault();
      if (evt === "dragleave" && e.relatedTarget) return;
      drop.classList.remove("over");
    });
  }
  drop.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) start(file);
  });

  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => e.preventDefault());
}

// --- ジョブ実行 -----------------------------------------------------------

function options() {
  const form = new FormData();
  form.append("model", $("#model").value);
  form.append("language", $("#language").value);
  form.append("max_line_width", $("#max_line_width").value);
  form.append("max_lines", $("#max_lines").value);
  form.append("max_cps", $("#max_cps").value);
  form.append("min_duration", $("#min_duration").value);
  form.append("style", $("#style").value);
  form.append("burn_video", $("#burn_video").checked ? "true" : "false");
  form.append("formats", "srt,vtt,txt");
  return form;
}

async function start(file) {
  stopPolling();
  $("#drop").classList.add("busy");
  $("#job").hidden = false;
  $("#job-result").hidden = true;
  $("#job-error").hidden = true;
  $("#job-name").textContent = file.name;
  $("#job-msg").textContent = `アップロード中… ${fmtBytes(file.size)}`;
  setStatus("queued", "準備中");
  setProgress(0);

  const form = options();
  form.append("file", file, file.name);

  let res;
  try {
    res = await fetch("/api/jobs", { method: "POST", body: form });
  } catch (err) {
    finishWithError("アップロードに失敗しました: " + err.message);
    return;
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    finishWithError(`サーバーエラー (${res.status})\n${text.slice(0, 400)}`);
    return;
  }
  const { id } = await res.json();
  state.jobId = id;
  poll();
}

function setStatus(kind, label) {
  const badge = $("#job-status");
  badge.className = `badge ${kind}`;
  badge.textContent = label;
}

function setProgress(frac) {
  $("#bar").style.width = `${Math.round(frac * 100)}%`;
}

function poll() {
  state.timer = setTimeout(async () => {
    if (!state.jobId) return;
    let job;
    try {
      job = await (await fetch(`/api/jobs/${state.jobId}`)).json();
    } catch {
      poll();
      return;
    }
    setProgress(job.progress);
    $("#job-msg").textContent = job.message || "";

    if (job.status === "running") setStatus("running", "処理中");
    else if (job.status === "queued") setStatus("queued", "順番待ち");

    if (job.status === "done") {
      setStatus("done", "完了");
      setProgress(1);
      renderResult(job);
      cleanup();
      refreshHistory();
      return;
    }
    if (job.status === "error") {
      setStatus("error", "失敗");
      finishWithError(job.error || "不明なエラー");
      cleanup();
      return;
    }
    poll();
  }, 600);
}

function stopPolling() {
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
}

function cleanup() {
  stopPolling();
  $("#drop").classList.remove("busy");
  $("#file").value = "";
}

function finishWithError(message) {
  $("#job").hidden = false;
  const box = $("#job-error");
  box.hidden = false;
  box.textContent = message;
  setStatus("error", "失敗");
  $("#job-msg").textContent = "";
  cleanup();
}

function renderResult(job) {
  $("#job-error").hidden = true;
  $("#job-result").hidden = false;

  const stats = $("#stats");
  stats.replaceChildren();
  const s = job.stats || {};
  const items = [
    ["字幕", `${s.cues} 枚`],
    ["文字数", `${s.chars}`],
    ["平均速度", `${s.cps} 字/秒`],
    ["音声の長さ", fmtTime(s.duration || 0)],
    ["処理時間", `${s.elapsed} 秒`],
  ];
  for (const [k, v] of items) {
    const wrap = el("span", {}, `${k} `);
    wrap.append(el("b", {}, v));
    stats.append(wrap);
  }

  const downloads = $("#downloads");
  downloads.replaceChildren();
  const labels = {
    srt: ["SRT", "字幕ファイル"],
    vtt: ["VTT", "Web 用"],
    txt: ["TXT", "文字起こし"],
    ass: ["ASS", "スタイル付き"],
    hardsub: ["MP4", "焼き込み動画"],
    softsub: ["MKV", "字幕トラック入り"],
    json: ["JSON", "単語タイムスタンプ"],
  };
  for (const [key, url] of Object.entries(job.files || {})) {
    const [name, note] = labels[key] || [key.toUpperCase(), ""];
    const a = el("a", { href: url, download: "" });
    a.append(name, el("span", { className: "ext" }, note));
    downloads.append(a);
  }

  const preview = $("#preview");
  preview.replaceChildren();
  for (const cue of job.cues || []) {
    const lines = el("div", { className: "lines" });
    cue.lines.forEach((line, i) => {
      if (i) lines.append(el("br"));
      lines.append(line);
    });
    preview.append(
      el(
        "div",
        { className: "cue" },
        el("div", { className: "time" }, `${fmtTime(cue.start)} → ${fmtTime(cue.end)}`),
        lines
      )
    );
  }
}

// --- 履歴 -----------------------------------------------------------------

async function refreshHistory() {
  let jobs;
  try {
    jobs = await (await fetch("/api/jobs")).json();
  } catch {
    return;
  }
  const done = jobs.filter((j) => j.status === "done");
  const sig = done.map((j) => j.id).join(",");
  // 変化がないのに DOM を作り直すとクリックが外れるので, 差分があるときだけ描画
  if (sig === state.historySig) return;
  state.historySig = sig;

  const section = $("#history");
  section.hidden = done.length === 0;
  const list = $("#history-list");
  list.replaceChildren();
  for (const job of done.slice(0, 8)) {
    const openBtn = el("button", {}, "表示");
    openBtn.addEventListener("click", () => showJob(job));
    list.append(
      el(
        "div",
        { className: "hitem" },
        el("span", { className: "name" }, job.filename),
        openBtn
      )
    );
  }
}

function showJob(job) {
  state.jobId = job.id;
  stopPolling();
  $("#job").hidden = false;
  $("#job-name").textContent = job.filename;
  setStatus("done", "完了");
  setProgress(1);
  $("#job-msg").textContent = "";
  renderResult(job);
  $("#job").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

boot();
