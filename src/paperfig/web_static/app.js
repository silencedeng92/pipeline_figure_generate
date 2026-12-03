"use strict";

const el = (id) => document.getElementById(id);
const inProgress = new Set(["generating", "vectorizing", "exporting"]);
const problem = new Set(["failed", "interrupted"]);
const statusName = {
  generating: "生成候选中", choosing: "等待选图", vectorizing: "重建 SVG 中", exporting: "导出 PDF 中",
  complete: "已完成", failed: "失败", interrupted: "已中断",
};
const steps = [
  ["generate", "生成候选"], ["choose", "等待选图"], ["vectorize", "重建 SVG"], ["export", "导出 PDF"],
];
const state = { jobs: [], choices: new Map(), active: null, loaded: false, pending: false, revision: 0 };
const dateFormat = new Intl.DateTimeFormat("zh-CN", { dateStyle: "short", timeStyle: "short" });
const mib = 1024 ** 2;
let references = [];
let refreshing = false;
let historyKey = "";
let progressKey = "";
let candidateKey = "";

function make(tag, className, content) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (content !== undefined) element.textContent = content;
  return element;
}

function message(id, value) {
  const element = el(id);
  if (element.textContent !== value) element.textContent = value;
  element.hidden = !value;
}

function assign(id, attribute, value) {
  const element = el(id);
  if (value && element.getAttribute(attribute) !== value) element.setAttribute(attribute, value);
  if (!value) element.removeAttribute(attribute);
}

function currentJob() {
  const id = location.hash.slice(1);
  return state.jobs.find((job) => job.id === (id || state.active));
}

function dateLabel(value) {
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return value && !Number.isNaN(date.valueOf()) ? dateFormat.format(date) : "";
}

function candidateLabel(number) {
  return `候选 ${String(number).padStart(2, "0")}`;
}

function duration(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(total / 60);
  return minutes ? `${minutes} 分 ${total % 60} 秒` : `${total} 秒`;
}

async function api(path, data) {
  const response = await fetch(path, data === undefined ? { cache: "no-store" } : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `请求失败（${response.status}）`);
  return payload;
}

function renderHistory(current) {
  const rows = state.jobs.map(({ id, project_name, status, created_at }) => [id, project_name, status, created_at]);
  const key = JSON.stringify([rows, current, state.loaded]);
  if (key === historyKey) return;
  historyKey = key;
  message("history-empty", state.loaded ? (rows.length ? "" : "暂无任务") : "正在读取任务…");
  message("history-count", rows.length ? String(rows.length) : "");
  const focused = document.activeElement?.getAttribute("href");
  const items = rows.map(([id, name, status, created]) => {
    const link = make("a", "history-item");
    link.href = `#${id}`;
    if (id === current) link.setAttribute("aria-current", "page");
    link.append(make("strong", "", name), make("span", "history-meta", `${dateLabel(created)} · ${statusName[status]}`));
    const item = make("li");
    item.append(link);
    return item;
  });
  el("history-list").replaceChildren(...items);
  if (document.activeElement === document.body && focused) {
    items.find((item) => item.firstElementChild.getAttribute("href") === focused)?.firstElementChild.focus();
  }
}

function renderProgress(job) {
  const key = JSON.stringify([job.id, job.status, job.stage, job.timings]);
  if (key !== progressKey) {
    progressKey = key;
    const current = job.status === "complete" ? steps.length : steps.findIndex(([stage]) => stage === (
      job.status === "choosing" ? "choose" : job.stage
    ));
    el("progress").replaceChildren(...steps.map(([stage, name], index) => {
      const entry = make("li");
      const active = index === current;
      const done = index < current;
      const failed = active && problem.has(job.status);
      entry.dataset.state = done ? "done" : failed ? "problem" : active ? "current" : "queued";
      if (active) entry.setAttribute("aria-current", "step");
      const marker = make("span", "progress-marker", done ? "✓" : String(index + 1));
      marker.setAttribute("aria-hidden", "true");
      const elapsed = job.timings?.[stage];
      let label = "待开始";
      if (done) label = Number.isFinite(elapsed) ? `已完成 · ${duration(elapsed)}` : "已完成";
      if (active) label = failed ? statusName[job.status] : stage === "choose" ? "等待选择" : "进行中";
      const detail = make("span", "progress-state", label);
      if (active && inProgress.has(job.status)) detail.id = "stage-clock";
      entry.append(marker, make("span", "progress-name", name), detail);
      return entry;
    }));
  }
  updateClock(job);
}

function updateClock(job) {
  const clock = el("stage-clock");
  if (clock && Number.isFinite(job?.stage_started_at)) {
    clock.textContent = `进行中 · ${duration(Date.now() / 1000 - job.stage_started_at)}`;
  }
}

function renderCandidates(job) {
  const key = JSON.stringify([job.id, job.candidates.map(({ number, png }) => [number, png])]);
  if (key === candidateKey) return;
  candidateKey = key;
  el("candidate-list").replaceChildren(...job.candidates.map((candidate) => {
    const item = make("div", "candidate");
    const label = make("label", "candidate-choice");
    const radio = make("input", "visually-hidden");
    radio.type = "radio";
    radio.name = "candidate";
    radio.value = candidate.number;
    const name = candidateLabel(candidate.number);
    radio.setAttribute("aria-label", name);
    const card = make("span", "candidate-card");
    const image = make("img");
    image.alt = "";
    image.src = candidate.png;
    image.loading = "lazy";
    const title = make("span", "candidate-name", name);
    title.append(make("span", "candidate-state"));
    card.append(image, title);
    label.append(radio, card);
    const original = make("a", "candidate-original", "查看原图");
    original.href = candidate.png;
    original.target = "_blank";
    original.rel = "noopener";
    original.setAttribute("aria-label", `在新标签页查看${name}原图`);
    item.append(label, original);
    return item;
  }));
}

function renderSelection(job) {
  const choice = state.choices.get(job.id) ?? job.selected_candidate;
  const candidate = job.candidates.find(({ number }) => number === choice);
  const working = inProgress.has(job.status);
  for (const card of el("candidate-list").children) {
    const radio = card.querySelector("input");
    const entry = job.candidates.find(({ number }) => number === Number(radio.value));
    radio.checked = entry.number === choice;
    radio.disabled = working || state.pending;
    card.querySelector(".candidate-state").textContent = entry.svg && entry.pdf ? "已有成品" : radio.checked ? "已选中" : "";
  }
  const busy = state.pending || Boolean(state.active);
  const retryingChoice = problem.has(job.status) && choice === job.selected_candidate;
  const hasResult = Boolean(candidate?.svg && candidate.pdf);
  const select = el("select-button");
  select.hidden = !candidate || (hasResult && choice === job.selected_candidate) || working || retryingChoice;
  select.disabled = busy;
  if (!select.hidden) {
    select.textContent = hasResult ? `选用${candidateLabel(choice)}的成品` : `重建${candidateLabel(choice)}`;
  }
  el("retry-button").disabled = busy;
  el("gallery-help").textContent = working && job.selected_candidate
    ? `正在处理${candidateLabel(job.selected_candidate)}。`
    : "选择一张候选来重建，或查看该候选已有的成品。";
  el("result").hidden = !hasResult;
  if (!hasResult) return;
  el("result-title").textContent = `${candidateLabel(choice)} · 对照结果`;
  el("trace-note").hidden = !candidate.traced;
  assign("source-img", "src", candidate.png);
  assign("source-link", "href", candidate.png);
  assign("result-img", "src", candidate.svg);
  assign("download-svg", "href", candidate.svg);
  assign("download-pdf", "href", candidate.pdf);
}

function render(focus = false) {
  const job = currentJob();
  renderHistory(job?.id);
  el("create-view").hidden = Boolean(job);
  el("job-view").hidden = !job;
  const otherActive = state.active && state.active !== job?.id;
  el("busy-notice").hidden = !otherActive;
  if (otherActive) el("active-link").href = `#${state.active}`;
  el("create-button").disabled = !state.loaded || state.pending || Boolean(state.active);
  if (job) {
    el("job-title").textContent = job.project_name;
    el("job-date").textContent = dateLabel(job.created_at);
    message("job-status", statusName[job.status]);
    el("job-status").dataset.status = job.status;
    renderProgress(job);
    el("job-error").hidden = !problem.has(job.status);
    el("job-error-title").textContent = job.status === "interrupted" ? "任务已中断" : "当前步骤失败";
    el("job-error-text").textContent = job.error || "可以从当前步骤重新开始。";
    el("gallery").hidden = !job.candidates.length;
    renderCandidates(job);
    renderSelection(job);
    message("pending-detail", job.status === "generating" ? `本批 ${job.num_candidates} 张候选将在生成完成后一起显示。` : "");
  }
  if (focus) el(job ? "job-title" : "create-title").focus();
}

async function refresh() {
  if (refreshing || state.pending) return;
  refreshing = true;
  const revision = state.revision;
  try {
    const snapshot = await api("/api/jobs");
    if (revision !== state.revision) return;
    state.jobs = snapshot.jobs;
    state.active = snapshot.active_job;
    state.loaded = true;
    if (!location.hash && state.active) history.replaceState(null, "", `#${state.active}`);
    message("network-error", "");
    render();
  } catch (error) {
    if (revision === state.revision) message("network-error", `暂时无法读取本地任务。${error.message}`);
  } finally {
    refreshing = false;
  }
}

function navigate() {
  message("job-action-error", "");
  render(true);
}

async function submit(path, prepare, errorId, after) {
  if (state.pending || state.active) return;
  message(errorId, "");
  state.pending = true;
  state.revision += 1;
  render();
  try {
    const job = await api(path, await prepare());
    const existing = state.jobs.some(({ id }) => id === job.id);
    state.jobs = existing ? state.jobs.map((entry) => entry.id === job.id ? job : entry) : [job, ...state.jobs];
    state.active = inProgress.has(job.status) ? job.id : null;
    state.choices.delete(job.id);
    after?.(job);
  } catch (error) {
    message(errorId, error.message);
  } finally {
    state.pending = false;
    render();
    refresh();
  }
}

function renderReferences() {
  const list = el("reference-list");
  list.hidden = !references.length;
  list.replaceChildren(...references.map((file, index) => {
    const row = make("li");
    const label = make("span", "", file.name);
    label.title = file.name;
    const remove = make("button", "", "移除");
    remove.type = "button";
    remove.setAttribute("aria-label", `移除 ${file.name}`);
    remove.addEventListener("click", () => {
      references.splice(index, 1);
      renderReferences();
      message("reference-error", "");
      (list.children[index] || list.lastElementChild)?.lastElementChild.focus();
      if (!references.length) el("references").focus();
    });
    row.append(label, remove);
    return row;
  }));
}

function addReferences(files) {
  const added = Array.from(files);
  if (!added.length) return;
  const all = [...references, ...added];
  let error = "";
  if (all.length > 8) error = "最多可上传 8 张参考图。";
  else if (all.some((file) => file.size === 0 || file.size > 8 * mib)) error = "单张图片必须大于 0 且不超过 8 MiB。";
  else if (all.reduce((total, file) => total + file.size, 0) > 24 * mib) error = "参考图总大小不能超过 24 MiB。";
  else if (added.some((file) => file.type
    ? !["image/png", "image/jpeg", "image/webp"].includes(file.type)
    : !/\.(png|jpe?g|webp)$/i.test(file.name))) error = "参考图支持 PNG、JPEG 和 WebP。";
  message("reference-error", error);
  if (error) return;
  references = all;
  renderReferences();
}

function encodeImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve({ name: file.name, data: reader.result.split(",", 2)[1] }));
    reader.addEventListener("error", () => reject(new Error(`无法读取参考图 ${file.name}。`)));
    reader.readAsDataURL(file);
  });
}

el("figure-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = Object.fromEntries(new FormData(form));
  for (const field of ["project_name", "method_text", "caption", "venue_style", "visual_constraints"]) {
    data[field] = data[field].trim();
  }
  if (!data.project_name || !data.caption || !data.venue_style || !data.method_text ||
      data.method_text.replace(/\s/g, "") === el("method-text").defaultValue.replace(/\s/g, "")) {
    message("form-error", "请填写项目名、图注和会议风格，并补充实际的方法内容。");
    return;
  }
  const files = references.slice();
  submit("/api/jobs", async () => ({
    ...data, num_candidates: Number(data.num_candidates), reference_images: await Promise.all(files.map(encodeImage)),
  }), "form-error", (job) => {
    form.reset();
    references = [];
    renderReferences();
    message("reference-error", "");
    history.pushState(null, "", `#${job.id}`);
    navigate();
  });
});

el("references").addEventListener("change", (event) => {
  addReferences(event.currentTarget.files);
  event.currentTarget.value = "";
});
const uploadArea = el("upload-area");
uploadArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadArea.dataset.dragging = "true";
});
uploadArea.addEventListener("dragleave", (event) => {
  if (!uploadArea.contains(event.relatedTarget)) delete uploadArea.dataset.dragging;
});
uploadArea.addEventListener("drop", (event) => {
  event.preventDefault();
  delete uploadArea.dataset.dragging;
  addReferences(event.dataTransfer.files);
});

el("candidate-list").addEventListener("change", (event) => {
  const job = currentJob();
  if (job) {
    state.choices.set(job.id, Number(event.target.value));
    renderSelection(job);
  }
});
el("select-button").addEventListener("click", () => {
  const job = currentJob();
  if (!job) return;
  const candidate = state.choices.get(job.id) ?? job.selected_candidate;
  submit(`/api/jobs/${encodeURIComponent(job.id)}/select`, () => ({ candidate }), "job-action-error");
});
el("retry-button").addEventListener("click", () => {
  const job = currentJob();
  if (job) submit(`/api/jobs/${encodeURIComponent(job.id)}/retry`, () => ({}), "job-action-error");
});

window.addEventListener("hashchange", navigate);
window.addEventListener("focus", refresh);
window.setInterval(refresh, 2500);
window.setInterval(() => updateClock(currentJob()), 1000);
render();
refresh();
