"use strict";

// ===================================================================
// ユーティリティ
// ===================================================================

const $ = (sel) => document.querySelector(sel);
const el = (tag, props = {}, ...kids) => {
  const node = document.createElement(tag);
  Object.assign(node, props);
  for (const kid of kids) {
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
};

// トークンは URL (?token=...) で渡され、sessionStorage に保持する
const params = new URLSearchParams(location.search);
if (params.get("token")) sessionStorage.setItem("jimaku-token", params.get("token"));
const token = () => sessionStorage.getItem("jimaku-token") || "";

function apiUrl(path) {
  const t = token();
  if (!t) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(t)}`;
}

async function api(path, opts = {}) {
  const headers = new Headers(opts.headers || {});
  const t = token();
  if (t) headers.set("X-Jimaku-Token", t);
  let init = opts;
  if (opts.json !== undefined) {
    headers.set("Content-Type", "application/json");
    init = { ...opts, body: JSON.stringify(opts.json), method: opts.method || "PATCH" };
  }
  const res = await fetch(path, { ...init, headers });
  if (res.status === 401) {
    throw new Error("認証が必要です。URL に ?token=... を付けて開き直してください。");
  }
  if (!res.ok) {
    let detail = "";
    try {
      detail = (await res.json()).detail || "";
    } catch {
      /* JSON でない応答は無視 */
    }
    throw new Error(detail || `サーバーエラー (${res.status})`);
  }
  return res;
}

const fmtTime = (s) => {
  const t = Math.max(0, Math.floor(s));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const sec = t % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`
           : `${m}:${String(sec).padStart(2, "0")}`;
};

const fmtBytes = (n) => {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
};

const fmtClock = (s) => (Number.isFinite(s) ? Number(s).toFixed(2) : "0.00");

// ===================================================================
// 状態
// ===================================================================

const state = {
  jobId: null,
  timer: null,
  startedAt: 0,
  historySig: "",
  cues: [],
  videoReady: false,
  uploadeAbort: null,
};

// ===================================================================
// 起動
// ===================================================================

async function boot() {
  bindRanges();
  bindDrop();
  bindButtons();
  try {
    const health = await (await api("/api/health")).json();
    renderEnv(health);
    fillModels(health.models, health.defaults.model);
    fillStyles(health.styles);
    if (health.defaults.language) $("#language").value = health.defaults.language;
    if (health.defaults.burn) $("#burn_video").checked = true;
  } catch (err) {
    $("#env").textContent = err.message;
    $("#drop").classList.add("busy");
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
  if (health.queue && health.queue.max) {
    box.append(` ・ 待機 ${health.queue.pending}/${health.queue.max}`);
  }
}

function fillModels(models, selected) {
  const sel = $("#model");
  sel.replaceChildren();
  let target = null;
  for (const [key, id] of Object.entries(models)) {
    sel.append(el("option", { value: key }, `${key}  (${id.split("/").pop()})`));
    if (key === selected || id === selected) target = key;
  }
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
  for (const s of [...styles].sort((a, b) => rank(a) - rank(b))) {
    sel.append(el("option", { value: s }, labels[s] || s));
  }
  if (styles.includes("standard")) sel.value = "standard";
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

// ===================================================================
// ドラッグ & ドロップ
// ===================================================================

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

function bindButtons() {
  $("#btn-cancel").addEventListener("click", cancelJob);
  $("#btn-retry").addEventListener("click", retryJob);
  $("#btn-clear").addEventListener("click", () => {
    stopPolling();
    $("#job").hidden = true;
  });
  $("#btn-save").addEventListener("click", saveCues);
  $("#player").addEventListener("timeupdate", () => syncOverlay());
  $("#player").addEventListener("seeked", () => syncOverlay());

  $("#ch-vertical").addEventListener("click", (e) => {
    $("#stage").classList.toggle("vertical");
    e.currentTarget.classList.toggle("on");
    layoutSubtitle();
  });
  $("#ch-safe").addEventListener("click", (e) => {
    const area = $("#safe-area");
    area.hidden = !area.hidden;
    e.currentTarget.classList.toggle("on", !area.hidden);
  });
  $("#prev-font").addEventListener("input", layoutSubtitle);
  $("#prev-pos").addEventListener("input", layoutSubtitle);
}

// ===================================================================
// ジョブ投入
// ===================================================================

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

function uploadFile(form, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    state.uploadeAbort = () => xhr.abort();
    xhr.open("POST", "/api/jobs");
    if (token()) xhr.setRequestHeader("X-Jimaku-Token", token());
    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    });
    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText));
        } catch {
          reject(new Error("応答を解釈できませんでした"));
        }
        return;
      }
      let detail = "";
      try {
        detail = JSON.parse(xhr.responseText).detail || "";
      } catch {
        detail = xhr.responseText.slice(0, 300);
      }
      const hint = { 413: "ファイルが大きすぎます", 429: "混み合っています。少し待ってください",
                     415: "対応していない形式です", 507: "サーバーの空き容量が不足しています" };
      reject(new Error(detail || hint[xhr.status] || `アップロード失敗 (${xhr.status})`));
    });
    xhr.addEventListener("error", () => reject(new Error("通信に失敗しました")));
    xhr.addEventListener("abort", () => reject(new Error("アップロードを中止しました")));
    form.append("file", file, file.name);
    xhr.send(form);
  });
}

async function start(file) {
  stopPolling();
  resetResult();
  $("#drop").classList.add("busy");
  $("#job").hidden = false;
  $("#job-name").textContent = file.name;
  $("#job-error").hidden = true;
  $("#job-actions").hidden = true;
  setStatus("queued", "準備中");
  setProgress(0);
  $("#job-msg").textContent = `アップロード中… ${fmtBytes(file.size)}`;
  state.startedAt = performance.now();

  try {
    const { id } = await uploadFile(options(), file, (frac) => {
      setProgress(frac * 0.08);
      $("#job-msg").textContent =
        `アップロード中… ${Math.round(frac * 100)}% (${fmtBytes(file.size)})`;
    });
    state.jobId = id;
    poll();
  } catch (err) {
    finishWithError(err.message);
  } finally {
    $("#drop").classList.remove("busy");
    $("#file").value = "";
    state.uploadeAbort = null;
  }
}

// ===================================================================
// 進捗
// ===================================================================

function setStatus(kind, label) {
  const badge = $("#job-status");
  badge.className = `badge ${kind}`;
  badge.textContent = label;
}

function setProgress(frac) {
  $("#bar").style.width = `${Math.round(Math.max(0, Math.min(1, frac)) * 100)}%`;
}

function poll() {
  state.timer = setTimeout(async () => {
    if (!state.jobId) return;
    let job;
    try {
      job = await (await api(`/api/jobs/${state.jobId}`)).json();
    } catch (err) {
      $("#job-msg").textContent = err.message;
      return;
    }
    setProgress(job.progress);

    const elapsed = (performance.now() - state.startedAt) / 1000;
    let msg = job.message || "";
    if (job.status === "running" && job.progress > 0.12) {
      const remain = (elapsed / job.progress) * (1 - job.progress);
      msg += ` ・ 経過 ${fmtTime(elapsed)} ・ 残り約 ${fmtTime(remain)}`;
    }
    $("#job-msg").textContent = msg;

    if (job.status === "running") setStatus("running", "処理中");
    else if (job.status === "queued") setStatus("queued", "順番待ち");

    if (job.status === "done") {
      setStatus("done", "完了");
      setProgress(1);
      renderResult(job);
      refreshHistory();
      return;
    }
    if (job.status === "error" || job.status === "cancelled") {
      setStatus(job.status === "error" ? "error" : "queued",
                job.status === "error" ? "失敗" : "中止");
      if (job.status === "error") finishWithError(job.error || "不明なエラー");
      else {
        $("#job-msg").textContent = "中止しました";
        $("#job-actions").hidden = false;
        $("#btn-cancel").hidden = true;
        $("#btn-retry").hidden = false;
      }
      refreshHistory();
      return;
    }
    poll();
  }, 600);
}

function stopPolling() {
  if (state.timer) clearTimeout(state.timer);
  state.timer = null;
}

function finishWithError(message) {
  $("#job").hidden = false;
  const box = $("#job-error");
  box.hidden = false;
  box.textContent = message;
  setStatus("error", "失敗");
  $("#job-msg").textContent = "";
  $("#job-actions").hidden = false;
  $("#btn-cancel").hidden = true;
  $("#btn-retry").hidden = !state.jobId;
}

async function cancelJob() {
  if (!state.jobId) return;
  const btn = $("#btn-cancel");
  btn.disabled = true;
  btn.textContent = "中断しています…";
  try {
    await api(`/api/jobs/${state.jobId}/cancel`, { method: "POST" });
  } catch (err) {
    $("#job-error").hidden = false;
    $("#job-error").textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "中断";
  }
}

async function retryJob() {
  if (state.uploadeAbort) {
    state.uploadeAbort();
    return;
  }
  if (!state.jobId) return;
  try {
    await api(`/api/jobs/${state.jobId}/retry`, { method: "POST" });
    resetResult();
    $("#job-error").hidden = true;
    $("#job-actions").hidden = true;
    setStatus("queued", "順番待ち");
    setProgress(0);
    state.startedAt = performance.now();
    poll();
  } catch (err) {
    $("#job-error").hidden = false;
    $("#job-error").textContent = err.message;
  }
}

// ===================================================================
// 結果表示
// ===================================================================

function resetResult() {
  $("#job-result").hidden = true;
  $("#editor").replaceChildren();
  $("#player").removeAttribute("src");
  $("#player").load();
  state.cues = [];
  state.videoReady = false;
}

function renderResult(job) {
  $("#job-error").hidden = true;
  $("#job-result").hidden = false;
  $("#job-actions").hidden = true;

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

  const notice = $("#job-notice");
  const warn = [];
  if (s.too_short) warn.push(`読む時間が足りない字幕が ${s.too_short} 枚`);
  if (s.too_fast) warn.push(`表示が速すぎる字幕が ${s.too_fast} 枚`);
  if (s.hardsub_stale) warn.push("字幕を修正したため、焼き込み動画は古い内容です");
  notice.hidden = warn.length === 0;
  notice.textContent = warn.length
    ? `${warn.join(" / ")}。設定を緩めるか、下の字幕修正で調整してください。`
    : "";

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
    source: ["元動画", "アップロードしたファイル"],
  };
  for (const [key, url] of Object.entries(job.files || {})) {
    const [name, note] = labels[key] || [key.toUpperCase(), ""];
    const a = el("a", { href: apiUrl(url), download: "" });
    a.append(name, el("span", { className: "ext" }, note));
    downloads.append(a);
  }

  state.cues = (job.cues || []).map((c) => ({
    start: c.start,
    end: c.end,
    lines: [...c.lines],
  }));
  renderEditor();
  setupPlayer(job);
}

function setupPlayer(job) {
  const player = $("#player");
  const src = job.files?.source ? apiUrl(job.files.source) : null;
  $("#preview-title").hidden = !src;
  $("#preview-wrap").hidden = !src;
  if (!src) return;
  player.src = src;
  state.videoReady = true;
  player.addEventListener("loadedmetadata", layoutSubtitle, { once: true });
  layoutSubtitle();
}

function activeCue(t) {
  for (const cue of state.cues) {
    if (t >= cue.start && t < cue.end) return cue;
  }
  return null;
}

function syncOverlay(force = false) {
  if (!state.videoReady) return;
  const t = $("#player").currentTime;
  const cue = activeCue(t);
  const overlay = $("#sub-overlay");
  const sig = cue ? `${cue.start}|${cue.lines.join("\n")}` : "";
  if (!force && overlay.dataset.sig === sig) return;
  overlay.dataset.sig = sig;
  overlay.replaceChildren();
  if (cue) {
    for (const line of cue.lines) overlay.append(el("span", {}, line));
  }
  // エディタ側のハイライト
  const rows = $("#editor").children;
  for (let i = 0; i < rows.length; i += 1) {
    rows[i].classList.toggle("active", cue ? rows[i].dataset.start === String(cue.start) : false);
  }
}

function layoutSubtitle() {
  const stage = $("#stage");
  const overlay = $("#sub-overlay");
  const scale = Number($("#prev-font").value) / 100;
  const base = Math.max(11, stage.clientHeight * 0.055 * scale);
  overlay.style.fontSize = `${base}px`;
  overlay.style.bottom = `${Number($("#prev-pos").value)}%`;
  syncOverlay(true);
}

// ===================================================================
// 字幕エディタ
// ===================================================================

function renderEditor() {
  const box = $("#editor");
  box.replaceChildren();
  state.cues.forEach((cue, i) => {
    const start = el("input", {
      type: "number", step: "0.01", min: "0", value: fmtClock(cue.start), className: "t-start",
    });
    const end = el("input", {
      type: "number", step: "0.01", min: "0", value: fmtClock(cue.end), className: "t-end",
    });
    const dur = el("span", { className: "dur" }, `${(cue.end - cue.start).toFixed(2)}s`);

    const updateDur = () => {
      const s = Number(start.value);
      const e = Number(end.value);
      dur.textContent = e > s ? `${(e - s).toFixed(2)}s` : "—";
      dur.style.color = e > s ? "" : "var(--danger)";
    };
    start.addEventListener("input", updateDur);
    end.addEventListener("input", updateDur);

    const text = el("textarea", { className: "cue-text", rows: "2" });
    text.value = cue.lines.join("\n");

    const fields = el(
      "div",
      { className: "cue-fields" },
      el("div", { className: "cue-times" }, start, el("span", {}, "→"), end, dur),
      text
    );

    const row = el("div", { className: "cue-row" }, el("div", { className: "cue-idx" }, `${i + 1}`), fields);
    row.dataset.start = String(cue.start);
    row.dataset.index = String(i);
    box.append(row);
  });
}

function collectCues() {
  const rows = [...$("#editor").children];
  return rows.map((row, i) => {
    const start = Number(row.querySelector(".t-start").value);
    const end = Number(row.querySelector(".t-end").value);
    const lines = row
      .querySelector(".cue-text")
      .value.split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      throw new Error(`${i + 1}番目の時刻が不正です`);
    }
    if (lines.length === 0) throw new Error(`${i + 1}番目が空です`);
    return { start, end, lines };
  });
}

async function saveCues() {
  const btn = $("#btn-save");
  const msg = $("#save-msg");
  msg.className = "save-msg";
  msg.textContent = "";
  let cues;
  try {
    cues = collectCues();
  } catch (err) {
    msg.className = "save-msg err";
    msg.textContent = err.message;
    return;
  }
  btn.disabled = true;
  btn.textContent = "保存中…";
  try {
    const job = await (await api(`/api/jobs/${state.jobId}/cues`, { method: "PATCH", json: { cues } })).json();
    state.cues = job.cues.map((c) => ({ start: c.start, end: c.end, lines: [...c.lines] }));
    renderEditor();
    renderResult(job);
    msg.textContent = "保存しました（ダウンロードし直してください）";
  } catch (err) {
    msg.className = "save-msg err";
    msg.textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "保存して字幕を更新";
  }
}

// ===================================================================
// 履歴
// ===================================================================

async function refreshHistory() {
  let jobs;
  try {
    jobs = await (await api("/api/jobs")).json();
  } catch {
    return;
  }
  const done = jobs.filter((j) => j.status === "done");
  const sig = done.map((j) => j.id).join(",");
  if (sig === state.historySig) return;
  state.historySig = sig;

  $("#history").hidden = done.length === 0;
  const list = $("#history-list");
  list.replaceChildren();
  for (const job of done.slice(0, 8)) {
    const open = el("button", {}, "表示");
    open.addEventListener("click", () => showJob(job));
    const del = el("button", {}, "削除");
    del.addEventListener("click", () => deleteJob(job));
    list.append(
      el(
        "div",
        { className: "hitem" },
        el("span", { className: "name" }, job.filename),
        el("span", { className: "hbtns" }, open, del)
      )
    );
  }
}

async function deleteJob(job) {
  if (!confirm(`「${job.filename}」の生成物を削除しますか？`)) return;
  try {
    await api(`/api/jobs/${job.id}`, { method: "DELETE" });
    if (state.jobId === job.id) {
      state.jobId = null;
      $("#job").hidden = true;
    }
    refreshHistory();
  } catch (err) {
    alert(err.message);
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
