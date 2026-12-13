const DEFAULT_CONFIG = {
  direction: "en-zh", d_model: 256, nhead: 8,
  encoder_layers: 4, decoder_layers: 4, dim_feedforward: 1024,
  dropout: 0.1, max_len: 100, batch_size: 32, epochs: 10,
  min_freq: 2, warmup: 4000, seed: 42, optimizer: "adam"
};

const CONFIG_FIELDS = {
  direction: "cfgDirection", d_model: "cfgDModel", nhead: "cfgNhead",
  encoder_layers: "cfgEncoderLayers", decoder_layers: "cfgDecoderLayers",
  dim_feedforward: "cfgDimFeedforward", dropout: "cfgDropout",
  max_len: "cfgMaxLen", batch_size: "cfgBatchSize", epochs: "cfgEpochs",
  min_freq: "cfgMinFreq", warmup: "cfgWarmup", seed: "cfgSeed",
  optimizer: "cfgOptimizer"
};

const HP_FIELDS = {
  direction: "hpDirection", epochs: "hpEpochs", batch_size: "hpBatchSize",
  d_model: "hpDModel", nhead: "hpNhead", encoder_layers: "hpEncoderLayers",
  decoder_layers: "hpDecoderLayers", dim_feedforward: "hpDimFeedforward",
  dropout: "hpDropout", max_len: "hpMaxLen", min_freq: "hpMinFreq", warmup: "hpWarmup"
};

const state = {
  currentPage: "inference",
  config: { ...DEFAULT_CONFIG },
  dataset: { loaded: false, total: 0, train: 0, validation: 0, test: 0, path: "data/cmn.txt" },
  training: { status: "idle", epoch: 0, total_epochs: 10, progress: 0, train_loss: null, val_loss: null, best_val_loss: null, history: [], logs: [] },
  models: [],
  activeModel: null,
  translationHistory: [],
  currentTranslation: "",
  uiDirection: "en-zh",
  uiDirectionTouched: false,
  backendOk: false,
  toastTimer: null
};

const $ = (id) => document.getElementById(id);

// ── API helper ──────────────────────────────────────────────────────────

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) }
  });
  let data;
  try { data = await response.json(); }
  catch (err) { throw new Error(`后端返回了无效响应 (HTTP ${response.status})`); }
  if (!response.ok || data.success === false) throw new Error(data.error || `请求失败 (HTTP ${response.status})`);
  return data;
}

// ── UI utilities ────────────────────────────────────────────────────────

function escapeHtml(v) { return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
const fmtNum = v => Number.isFinite(Number(v)) ? Number(v).toLocaleString("zh-CN") : "—";
const fmtLoss = v => Number.isFinite(Number(v)) ? Number(v).toFixed(4) : "—";
const fmtBytes = b => { b = Number(b); if (!Number.isFinite(b) || b < 0) return "—"; if (b < 1024) return b + " B"; if (b < 1048576) return (b / 1024).toFixed(1) + " KB"; return (b / 1048576).toFixed(1) + " MB"; };
const fmtDate = v => v ? new Date(v).toLocaleString("zh-CN", { hour12: false, month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }) : "—";

function showToast(msg, isError = false) {
  $("toastMessage").textContent = msg;
  $("toastIcon").textContent = isError ? "!" : "✓";
  $("toast").classList.toggle("error", isError);
  $("toast").classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => $("toast").classList.remove("show"), 3200);
}

function setBusy(button, busy) { if (!button) return; button.disabled = busy; button.classList.toggle("is-loading", busy); }

// ── Page switching ───────────────────────────────────────────────────────

function switchPage(name) {
  const page = $(`page-${name}`); if (!page) return;
  state.currentPage = name;
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p === page));
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  $("breadcrumbCurrent").textContent = page.dataset.title;
  document.title = `${page.dataset.title} · LinguaLab`;
  if (name === "training") refreshStatus();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
document.querySelectorAll(".nav-item[data-page]").forEach(b => b.addEventListener("click", () => switchPage(b.dataset.page)));
document.querySelectorAll("[data-go]").forEach(b => b.addEventListener("click", () => switchPage(b.dataset.go)));

// ── Backend status ──────────────────────────────────────────────────────

async function refreshStatus(showErrorToast = false) {
  try {
    const data = await api("/api/status");
    state.backendOk = true;
    applyStatus(data);
    $("backendError").hidden = true;
    return data;
  } catch (err) {
    state.backendOk = false;
    $("serverStatus").className = "runtime-badge disconnected";
    $("serverStatus").innerHTML = '<i></i>后端未连接';
    $("sidebarDevice").textContent = "后端未连接";
    $("sidebarGpu").textContent = "请启动 Flask: python app.py";
    $("backendError").hidden = false;
    $("backendError").innerHTML = `<svg><use href="#i-info"/></svg><div><strong>后端未连接</strong><span>请在项目目录运行 <code>python app.py</code> 启动 Flask，然后访问 <code>http://localhost:5000</code>。</span></div>`;
    $("startTrainingButton").disabled = true;
    $("loadDatasetButton").disabled = true;
    $("translateButton").disabled = true;
    $("evaluateButton").disabled = true;
    if (showErrorToast) showToast("后端未连接，请先启动 Flask + PyTorch", true);
    return null;
  }
}

function applyStatus(data) {
  const env = data.environment || {};
  state.backendOk = true;
  const deviceLabel = env.cuda_available ? `CUDA · ${env.gpu_name || "GPU"}` : `CPU · PyTorch ${env.torch_version || ""}`;
  $("sidebarDevice").textContent = deviceLabel;
  $("sidebarGpu").textContent = env.gpu_name ? `CUDA 可用` : env.device === "cpu" ? "CPU 模式" : env.torch_version;
  $("serverStatus").className = "runtime-badge connected";
  $("serverStatus").innerHTML = '<i></i>后端已连接';

  // config
  state.config = { ...DEFAULT_CONFIG, ...(data.config || {}) };
  fillConfig(state.config);
  fillHyperParams(state.config);

  // dataset
  const ds = data.dataset || {};
  state.dataset = {
    loaded: Boolean(ds.loaded), total: ds.total || 0,
    train: ds.train?.count ?? ds.train ?? 0,
    validation: ds.validation?.count ?? ds.validation ?? 0,
    test: ds.test?.count ?? ds.test ?? 0,
    path: ds.path || "data/cmn.txt", size: ds.size || 0
  };
  // preview table data — engine returns samples
  state.dataset.samples = ds.samples || [];
  renderDataset();

  // training
  state.training = { ...state.training, ...(data.training || {}) };
  if (state.training.status === "running") pollTraining();
  renderTraining();

  // models
  state.models = data.models || [];
  state.activeModel = data.active_model || null;
  renderModels();
  renderInference();
}

// ── Dataset ─────────────────────────────────────────────────────────────

async function loadDataset() {
  const button = $("loadDatasetButton"); setBusy(button, true);
  try {
    const res = await api("/api/dataset/load", {
      method: "POST", body: JSON.stringify({ path: $("datasetPath").value.trim() })
    });
    state.dataset = { loaded: true, total: res.dataset.total, train: res.dataset.train.count, validation: res.dataset.validation.count, test: res.dataset.test.count, path: res.dataset.path, size: res.dataset.size };
    state.dataset.samples = res.dataset.samples || [];
    renderDataset();
    showToast(`语料加载成功，共 ${fmtNum(res.dataset.total)} 对`);
  } catch (err) { showToast(err.message, true); }
  finally { setBusy(button, false); refreshStatus(); }
}

function renderDataset() {
  const d = state.dataset;
  $("statTotal").textContent = fmtNum(d.total);
  $("statTrain").textContent = fmtNum(d.train);
  $("statValidation").textContent = fmtNum(d.validation);
  $("statTest").textContent = fmtNum(d.test);
  $("donutTotal").textContent = fmtNum(d.total);
  $("legendTrain").textContent = fmtNum(d.train);
  $("legendValidation").textContent = fmtNum(d.validation);
  $("legendTest").textContent = fmtNum(d.test);
  $("datasetMeta").textContent = d.loaded ? `${d.path} · 固定种子划分` : "等待加载数据集";
  $("datasetFileSize").textContent = d.loaded ? fmtBytes(d.size) : "—";

  const samples = state.dataset.samples || [];
  if (d.loaded) {
    $("datasetLoadState").classList.add("loaded");
    $("datasetLoadState").querySelector("strong").textContent = "语料已就绪";
    $("datasetLoadState").querySelector("small").textContent = `${fmtNum(d.total)} PAIRS`;
  }

  $("datasetTableBody").innerHTML = samples.length ? samples.map((p, i) => {
    const split = p.split || ["train", "validation", "test"][i % 3];
    return `<tr><td>${i + 1}</td><td class="source-text">${escapeHtml(p.en || p.english)}</td><td>${escapeHtml(p.zh || p.chinese)}</td><td><span class="split-tag ${split}">${split === "train" ? "训练集" : split === "validation" ? "验证集" : "测试集"}</span></td><td class="table-source">Tatoeba · CC-BY</td></tr>`;
  }).join("") : d.loaded ? '<tr><td colspan="5" class="empty-cell">样本加载中</td></tr>' : '<tr><td colspan="5" class="empty-cell">请先加载数据集</td></tr>';
  $("tabAllCount").textContent = fmtNum(d.total);
  $("loadDatasetButton").disabled = !state.backendOk;
}

// ── Config ──────────────────────────────────────────────────────────────

function fillConfig(c) {
  Object.entries(CONFIG_FIELDS).forEach(([k, id]) => { if ($(id)) $(id).value = c[k] ?? $(id).value; });
  updateConfigSummary();
}

function collectConfig() {
  const cfg = {};
  Object.entries(CONFIG_FIELDS).forEach(([k, id]) => {
    cfg[k] = ["direction", "optimizer"].includes(k) ? $(id).value : Number($(id).value);
  });
  return cfg;
}

function fillHyperParams(c) {
  Object.entries(HP_FIELDS).forEach(([k, id]) => { if ($(id)) $(id).value = c[k] ?? $(id).value; });
}

function collectHyperParams() {
  const cfg = {};
  Object.entries(HP_FIELDS).forEach(([k, id]) => {
    if (!$(id)) return;
    cfg[k] = k === "direction" ? $(id).value : Number($(id).value);
  });
  return cfg;
}

async function saveHyperParams() {
  const cfg = collectHyperParams();
  if (cfg.d_model % cfg.nhead !== 0) { showToast("模型维度必须能被注意力头数整除", true); return; }
  const btn = $("saveHyperParamsButton"); setBusy(btn, true);
  try {
    await api("/api/config", { method: "POST", body: JSON.stringify(cfg) });
    showToast("超参数已保存，将用于下一次训练");
    await refreshStatus();
  } catch (err) { showToast(err.message, true); }
  finally { setBusy(btn, false); }
}

function updateConfigSummary() {
  const c = collectConfig();
  $("summaryLayers").textContent = `${c.encoder_layers + c.decoder_layers} layers`;
  $("summaryHeads").textContent = `${c.nhead} heads`;
  $("summaryDimension").textContent = c.d_model;
  $("summaryDirection").textContent = c.direction === "zh-en" ? "ZH → EN" : "EN → ZH";
  $("pipelineEncoder").textContent = c.encoder_layers;
  $("pipelineDecoder").textContent = c.decoder_layers;
  $("trainingRunName").textContent = `Transformer · ${c.direction.toUpperCase()} · ${c.d_model}D · ${c.encoder_layers}+${c.decoder_layers}L`;
}

async function saveConfig() {
  const cfg = collectConfig();
  if (cfg.d_model % cfg.nhead !== 0) { showToast("d_model 必须能被 nhead 整除", true); return; }
  try {
    await api("/api/config", { method: "POST", body: JSON.stringify(cfg) });
    showToast("配置已保存到后端");
  } catch (err) { showToast(err.message, true); }
}

// ── Training ────────────────────────────────────────────────────────────

async function startTraining() {
  if (!state.dataset.loaded) { showToast("请先加载数据集", true); switchPage("dataset"); return; }
  if (state.training.status === "running" || state.training.status === "starting") {
    showToast("训练正在进行中");
    pollTraining();
    renderTraining();
    return;
  }
  // 乐观状态：点击后立即反馈，避免"点了没反应"
  state.training.status = "starting";
  state.training.progress = 0;
  state.training.current_epoch = 1;
  renderTraining();
  showToast("正在启动训练…");
  try {
    await api("/api/train/start", { method: "POST", body: "{}" });
    state.training.status = "running";
    state.training.current_epoch = 1;
    renderTraining();
    pollTraining();
    showToast("训练已开始");
  } catch (err) {
    const msg = err.message || "训练启动失败";
    if (msg.includes("运行中") || msg.includes("进行中")) {
      // 后端已在训练（如页面刷新前就已开始），同步为运行态并开始轮询
      state.training.status = "running";
      renderTraining();
      pollTraining();
      showToast("训练正在进行中");
    } else {
      state.training.status = "idle";
      renderTraining();
      showToast(msg, true);
    }
  }
}

async function stopTraining() {
  try { await api("/api/train/stop", { method: "POST", body: "{}" }); showToast("已发送停止信号"); }
  catch (err) { showToast(err.message, true); }
}

async function pollTraining() {
  if (state._pollTimer) return;
  state._pollTimer = setInterval(async () => {
    try {
      const data = await api("/api/train/status");
      const t = data.training;
      state.training = { ...state.training, ...t };
      renderTraining();
      if (t.status !== "running") {
        clearInterval(state._pollTimer); state._pollTimer = null;
        refreshStatus();
        showToast(t.status === "completed" ? "训练完成，可前往模型管理加载" : `训练状态: ${t.status}`);
      }
    } catch (err) { /* network hiccup, retry */ }
  }, 2500);
}

function renderTraining() {
  const t = state.training;
  const status = t.status || "idle";
  const running = status === "running";
  const starting = status === "starting";
  const total = Number(t.total_epochs || 0);
  const doneEpochs = Number(t.epoch || 0);
  const curEpoch = Number(t.current_epoch || (running ? doneEpochs + 1 : 0));
  const preparing = starting || (running && Number(t.progress) < 1);
  const ext = Boolean(t.external);

  $("trainingModePill").className = `mode-pill ${starting ? "running" : status}`;
  $("trainingModePill").innerHTML = `<i></i>${running ? "训练中" : starting ? "启动中" : status === "completed" ? "训练完成" : status === "stopped" ? "已停止" : status === "error" ? "训练失败" : "空闲"}`;
  $("navRunningDot").hidden = !(running || starting);
  $("startTrainingButton").disabled = running || starting || !state.backendOk;
  $("startTrainingButton").classList.toggle("is-loading", starting);
  $("stopTrainingButton").disabled = !running || ext;
  $("trainingTaskMeta").textContent = ext
    ? "外部训练进程运行中（后台脚本）"
    : starting ? "正在初始化训练线程…"
    : running ? `正在执行第 ${curEpoch || 1} / ${total || "?"} 轮`
    : status === "completed" ? `训练完成，最佳验证损失 ${fmtLoss(t.best_val_loss)}`
    : status === "stopped" ? "训练已停止，可重新开始"
    : status === "error" ? `训练失败：${t.error || "未知错误"}`
    : state.dataset.loaded ? "语料与配置就绪，点击开始训练"
    : "请先加载数据集";

  const pct = Math.max(0, Math.min(100, Number(t.progress) || (total ? doneEpochs / total * 100 : 0)));
  $("trainingProgress").style.width = preparing ? "0%" : pct + "%";
  $("trainingProgress").parentElement.classList.toggle("indeterminate", preparing);
  $("trainingProgressText").textContent = preparing ? "进行中" : Math.round(pct) + "%";
  $("trainingEpochText").textContent = ext
    ? "进度请查看训练日志"
    : starting ? "准备中…"
    : running ? `第 ${curEpoch || 1} / ${total || "?"} 轮进行中`
    : doneEpochs ? `已完成 ${doneEpochs} / ${total} 轮`
    : "尚未开始";
  $("metricEpoch").textContent = ext ? "—" : (running || starting) ? `${curEpoch || 1} / ${total || "?"}` : doneEpochs ? `${doneEpochs} / ${total}` : "—";
  const latest = t.history?.at(-1);
  $("metricTrainLoss").textContent = fmtLoss(t.train_loss ?? latest?.train_loss);
  $("metricValidationLoss").textContent = fmtLoss(t.val_loss ?? latest?.val_loss);
  $("metricBestLoss").textContent = fmtLoss(t.best_val_loss);

  $("trainingLogs").textContent = (t.logs || []).join("\n") || "等待训练日志……";
  $("trainingLogs").scrollTop = $("trainingLogs").scrollHeight;

  $("historyTableBody").innerHTML = (t.history || []).slice().reverse().map((h, i) =>
    `<tr><td>${h.epoch}</td><td>${fmtLoss(h.train_loss)}</td><td>${fmtLoss(h.val_loss)}</td><td>${escapeHtml(h.learning_rate ?? h.lr ?? "—")}</td><td><span class="real-label">已记录</span></td></tr>`
  ).join("") || '<tr><td colspan="5" class="empty-cell">暂无训练记录</td></tr>';

  drawLossChart(t.history || []);
  drawAccuracyChart(t.history || []);
}

function drawLossChart(history) {
  const svg = $("lossChart"); svg.replaceChildren();
  const NS = "http://www.w3.org/2000/svg";
  const c = (tag, attrs = {}, txt, parent = svg) => {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    if (txt) el.textContent = txt;
    parent.appendChild(el); return el;
  };
  const valid = history.filter(h => Number.isFinite(Number(h.train_loss)) && Number.isFinite(Number(h.val_loss)));
  if (!valid.length) {
    c("text", { x: 360, y: 130, "text-anchor": "middle", class: "chart-placeholder" }, "开始训练后，这里将逐轮绘制真实损失");
    return;
  }
  const left = 45, right = 700, top = 20, bottom = 235;
  const maxVal = Math.max(...valid.flatMap(h => [Number(h.train_loss), Number(h.val_loss)])) * 1.05 || 5;
  const x = i => valid.length === 1 ? (left + right) / 2 : left + i * (right - left) / (valid.length - 1);
  const y = v => bottom - (v / maxVal) * (bottom - top);
  for (let i = 0; i <= 4; i++) {
    const rowY = top + i * (bottom - top) / 4;
    c("line", { x1: left, y1: rowY, x2: right, y2: rowY, class: "chart-grid" });
    c("text", { x: left - 8, y: rowY + 3, "text-anchor": "end", class: "chart-axis-text" }, (maxVal * (4 - i) / 4).toFixed(1));
  }
  ["train_loss", "val_loss"].forEach(key => {
    const prefix = key === "train_loss" ? "train" : "val";
    const pts = valid.map((h, i) => `${x(i)},${y(Number(h[key]))}`).join(" ");
    c("polyline", { points: pts, class: prefix + "-line" });
    valid.forEach((h, i) => c("circle", { cx: x(i), cy: y(Number(h[key])), r: 3, class: prefix + "-point" }));
  });
  valid.forEach((h, i) => {
    if (i === 0 || i === valid.length - 1 || i % Math.ceil(valid.length / 8) === 0)
      c("text", { x: x(i), y: 260, "text-anchor": "middle", class: "chart-axis-text" }, String(h.epoch));
  });
}

function drawAccuracyChart(history) {
  const svg = $("accuracyChart"); if (!svg) return;
  svg.replaceChildren();
  const NS = "http://www.w3.org/2000/svg";
  const c = (tag, attrs = {}, txt, parent = svg) => {
    const el = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    if (txt) el.textContent = txt;
    parent.appendChild(el); return el;
  };
  const valid = history.filter(h => Number.isFinite(Number(h.train_acc)) && Number.isFinite(Number(h.val_acc)));
  if (!valid.length) {
    c("text", { x: 360, y: 130, "text-anchor": "middle", class: "chart-placeholder" }, "训练后这里将逐轮绘制 token 准确率");
    return;
  }
  const left = 45, right = 700, top = 20, bottom = 235;
  const x = i => valid.length === 1 ? (left + right) / 2 : left + i * (right - left) / (valid.length - 1);
  const y = v => bottom - (Math.max(0, Math.min(100, v)) / 100) * (bottom - top);
  for (let i = 0; i <= 4; i++) {
    const rowY = top + i * (bottom - top) / 4;
    c("line", { x1: left, y1: rowY, x2: right, y2: rowY, class: "chart-grid" });
    c("text", { x: left - 8, y: rowY + 3, "text-anchor": "end", class: "chart-axis-text" }, String(100 - i * 25) + "%");
  }
  ["train_acc", "val_acc"].forEach(key => {
    const prefix = key === "train_acc" ? "train" : "val";
    const pts = valid.map((h, i) => `${x(i)},${y(Number(h[key]))}`).join(" ");
    c("polyline", { points: pts, class: prefix + "-line" });
    valid.forEach((h, i) => c("circle", { cx: x(i), cy: y(Number(h[key])), r: 3, class: prefix + "-point" }));
  });
  valid.forEach((h, i) => {
    if (i === 0 || i === valid.length - 1 || i % Math.ceil(valid.length / 8) === 0)
      c("text", { x: x(i), y: 260, "text-anchor": "middle", class: "chart-axis-text" }, String(h.epoch));
  });
  const cap = $("accuracyChartCaption");
  if (cap) { const last = valid.at(-1); cap.textContent = `最新：训练 ${last.train_acc}% · 验证 ${last.val_acc}%`; }
}

// ── Models ──────────────────────────────────────────────────────────────

function renderModels() {
  const list = state.models || [];
  const active = state.activeModel;
  $("registryCount").textContent = fmtNum(list.length);
  $("activeRegistryModel").textContent = active || "未加载";

  const query = ($("modelSearch")?.value || "").trim().toLowerCase();
  const filtered = list.filter(m => !query || m.filename.toLowerCase().includes(query));

  $("modelTableBody").innerHTML = filtered.length ? filtered.map(m => {
    const loaded = m.filename === active;
    return `<tr>
      <td><div class="model-name-cell"><span>${icon("model")}</span><div><strong>${escapeHtml(m.filename)}</strong><small>PYTORCH CHECKPOINT</small></div></div></td>
      <td>${escapeHtml((m.direction || "—").toUpperCase())}</td>
      <td>${escapeHtml(m.epoch ?? "—")}</td>
      <td>${fmtLoss(m.val_loss)}</td>
      <td>${fmtBytes(m.size)}</td>
      <td>${escapeHtml(fmtDate(m.created))}</td>
      <td>${loaded ? '<span class="loaded-label">已加载</span>' : `<button class="button button-secondary button-small" data-load="${escapeHtml(m.filename)}">加载模型</button>`}</td>
    </tr>`;
  }).join("") : '<tr><td colspan="7" class="empty-cell"><div class="table-empty"><span>' + icon("model") + '</span><strong>还没有模型检查点</strong><p>完成训练后 latest.pt / best.pt 会显示在这里。</p></div></td></tr>';

  document.querySelectorAll("[data-load]").forEach(btn => btn.addEventListener("click", () => loadModel(btn.dataset.load, btn)));
  const cur = state.models.find(m => m.filename === active);
  $("evaluationModelName").textContent = active ? `当前模型: ${active}` : "请先加载一个模型";
  $("evaluateButton").disabled = !active || !state.backendOk;
}

const icon = n => `<svg aria-hidden="true"><use href="#i-${n}"/></svg>`;

async function loadModel(filename, btn) {
  if (!filename) return;
  setBusy(btn, true);
  try { await api("/api/models/load", { method: "POST", body: JSON.stringify({ filename }) }); showToast(`已加载 ${filename}`); }
  catch (err) { showToast(err.message, true); }
  finally { setBusy(btn, false); refreshStatus(); }
}

$("modelSearch")?.addEventListener("input", renderModels);

async function refreshModels() { try { await refreshStatus(); showToast("模型列表已刷新"); } catch {} }

// ── Evaluate ────────────────────────────────────────────────────────────

async function runEvaluate() {
  if (!state.activeModel) { showToast("请先加载模型", true); return; }
  const limit = Number($("evaluationLimit").value) || 100;
  setBusy($("evaluateButton"), true);
  $("evaluationEmpty").hidden = true;
  $("evaluationResults").hidden = false;
  $("evaluationResults").innerHTML = '<div class="evaluation-empty"><span class="loading-spinner"></span><strong>逐句推理 + SacreBLEU 计算中…</strong></div>';
  try {
    const data = await api("/api/evaluate", { method: "POST", body: JSON.stringify({ limit }) });
    const r = data.evaluation;
    $("evaluationResults").innerHTML = `
      <div class="evaluation-score-row">
        <div class="bleu-score"><span>BLEU SCORE</span><strong>${Number(r.score).toFixed(2)}</strong><small>SacreBLEU · 0—100</small></div>
        <dl class="evaluation-details">
          <div><dt>Brevity Penalty</dt><dd>${Number(r.bp).toFixed(4)}</dd></div>
          <div><dt>译文 / 参考长度</dt><dd>${r.sys_len} / ${r.ref_len}</dd></div>
          <div><dt>N-gram Precision</dt><dd>${(r.precisions || []).map(v => Number(v).toFixed(1) + "%").join(" · ") || "—"}</dd></div>
        </dl>
      </div>
      <div class="table-scroll"><table><thead><tr><th>源文本</th><th>模型预测</th><th>真实参考</th></tr></thead><tbody>
        ${(r.samples || []).map(s => `<tr><td>${escapeHtml(s.source)}</td><td>${escapeHtml(s.prediction)}</td><td>${escapeHtml(s.reference)}</td></tr>`).join("")}
      </tbody></table></div>`;
    showToast("BLEU 评估完成");
  } catch (err) {
    $("evaluationResults").innerHTML = `<div class="evaluation-empty"><span>${icon("info")}</span><strong>评估失败</strong><p>${escapeHtml(err.message)}</p></div>`;
    showToast(err.message, true);
  } finally { setBusy($("evaluateButton"), false); }
}

// ── Inference (CORE — THE MAIN FEATURE) ─────────────────────────────────

const LANG_NAMES = { en: "英语", zh: "中文", EN: "英语", ZH: "中文" };

function activeModelDirection() {
  const m = state.models.find(x => x.filename === state.activeModel);
  return (m?.direction || state.config?.direction || "en-zh").toLowerCase();
}

function setUiDirection(dir) {
  dir = (dir || "en-zh").toLowerCase();
  state.uiDirection = dir;
  document.querySelectorAll(".lang-pill").forEach(p => p.classList.toggle("active", p.dataset.dir === dir));
  const [src, tgt] = dir.split("-");
  $("srcLangLabel").textContent = LANG_NAMES[src] || src.toUpperCase();
  $("tgtLangLabel").textContent = LANG_NAMES[tgt] || tgt.toUpperCase();
  $("inferenceInput").placeholder = src === "zh" ? "请输入中文文本…" : "请输入英文文本…";
  const modelDir = activeModelDirection();
  const matched = !!state.activeModel && modelDir === dir;
  $("translateButton").disabled = !matched || !state.backendOk;
  const notice = $("inferenceNotice");
  if (!state.activeModel) {
    notice.hidden = false;
    $("inferenceNoticeTitle").textContent = "尚未加载模型";
    $("inferenceNoticeText").textContent = "请先前往「模型管理」加载已训练的 Transformer 检查点，再进行真实神经机器翻译。";
  } else if (!matched) {
    notice.hidden = false;
    $("inferenceNoticeTitle").textContent = `当前模型方向不匹配（${modelDir.toUpperCase()}）`;
    $("inferenceNoticeText").textContent = `已加载的是 ${modelDir.toUpperCase()} 模型，切换到 ${dir.toUpperCase()} 需先加载对应方向的检查点（若已训练会自动加载）。`;
  } else {
    notice.hidden = true;
  }
  renderExamples();
}

async function ensureDirectionModel(dir) {
  if (activeModelDirection() === dir && state.activeModel) return true;
  const cand = state.models.find(m => (m.direction || "").toLowerCase() === dir && /best/i.test(m.filename))
            || state.models.find(m => (m.direction || "").toLowerCase() === dir);
  if (!cand) return false;
  try {
    await api("/api/models/load", { method: "POST", body: JSON.stringify({ filename: cand.filename }) });
    await refreshStatus();
    showToast(`已加载 ${cand.filename}`);
    return true;
  } catch (err) { showToast(err.message, true); return false; }
}

function renderInference() {
  const pill = $("modelPill");
  if (state.activeModel) {
    pill.classList.add("loaded");
    $("modelPillText").textContent = state.activeModel;
    pill.title = `已加载 · ${activeModelDirection().toUpperCase()}`;
    // 用户尚未手动切换方向时，让界面方向对齐已加载模型
    if (!state.uiDirectionTouched) state.uiDirection = activeModelDirection();
  } else {
    pill.classList.remove("loaded");
    $("modelPillText").textContent = "未加载模型";
  }
  setUiDirection(state.uiDirection);
  renderHistory();
}

function renderExamples() {
  const c = $("realExampleList");
  if (!c) return;
  if (!state.dataset.loaded || !state.dataset.samples?.length) {
    c.innerHTML = '<span class="example-placeholder">语料加载后显示示例</span>';
    return;
  }
  const dir = state.uiDirection;
  let samples = state.dataset.samples.filter(s => s.en && s.zh);
  if (!samples.length) samples = state.dataset.samples;
  const readable = samples.filter(s => {
    const t = dir === "zh-en" ? s.zh : s.en;
    return t && t.length >= 14 && t.length <= 64;
  });
  const picks = (readable.length >= 4 ? readable : samples).slice(0, 6);
  c.innerHTML = picks.map(s => {
    const src = dir === "zh-en" ? s.zh : s.en;
    return `<button class="example-chip" type="button" data-source="${escapeHtml(src)}">${escapeHtml(src)}</button>`;
  }).join("");
  c.querySelectorAll("[data-source]").forEach(btn => btn.addEventListener("click", () => {
    $("inferenceInput").value = btn.dataset.source;
    updateInferenceCount();
    $("inferenceInput").focus();
  }));
}

function renderHistory() {
  const c = $("translationHistory");
  if (!c) return;
  if (!state.translationHistory.length) {
    c.innerHTML = `<div class="history-empty">${icon("clock")}<span>暂无翻译记录</span></div>`;
    return;
  }
  c.innerHTML = state.translationHistory.map(item =>
    `<div class="history-item" data-source="${escapeHtml(item.source)}"><div class="hi-src">${escapeHtml(item.source)}<span class="hi-dir">${escapeHtml((item.direction || "en-zh").toUpperCase())}</span></div><div class="hi-tgt">${escapeHtml(item.translation)}</div></div>`
  ).join("");
  c.querySelectorAll(".history-item[data-source]").forEach(el => el.addEventListener("click", () => {
    $("inferenceInput").value = el.dataset.source;
    updateInferenceCount();
    $("inferenceInput").focus();
  }));
}

function updateInferenceCount() { $("srcCount").textContent = `${($("inferenceInput")?.value || "").length} / 500`; }

async function doTranslate() {
  const text = ($("inferenceInput")?.value || "").trim();
  if (!state.activeModel) { showToast("请先加载模型", true); switchPage("models"); return; }
  if (!text) { showToast("请输入要翻译的文本", true); $("inferenceInput").focus(); return; }
  if (activeModelDirection() !== state.uiDirection) {
    const ok = await ensureDirectionModel(state.uiDirection);
    if (!ok) { showToast(`请先加载 ${state.uiDirection.toUpperCase()} 方向的模型`, true); return; }
  }
  const btn = $("translateButton");
  setBusy(btn, true);
  $("copyOutputBtn").disabled = true;
  const out = $("inferenceOutput");
  out.classList.add("is-loading");
  out.innerHTML = '<span class="trans-placeholder">模型推理中…</span>';
  $("outputState").textContent = "推理中";
  try {
    const res = await api("/api/translate", { method: "POST", body: JSON.stringify({ text, direction: state.uiDirection }) });
    const output = res.translation || res.prediction || res.output || "(无输出)";
    out.classList.remove("is-loading");
    out.textContent = output;
    state.currentTranslation = output;
    $("outputState").textContent = "推理完成";
    $("tokensHint").textContent = `${res.tokens_in} → ${res.tokens_out} tokens`;
    $("copyOutputBtn").disabled = false;
    const oovNotice = $("oovNotice");
    if (oovNotice) {
      if (res.unk_ratio > 0 && res.oov_tokens && res.oov_tokens.length) {
        oovNotice.hidden = false;
        const ot = $("oovTokens");
        if (ot) ot.textContent = res.oov_tokens.slice(0, 5).join("、");
      } else {
        oovNotice.hidden = true;
      }
    }
    state.translationHistory.unshift({ source: text, translation: output, direction: res.direction || state.uiDirection });
    state.translationHistory = state.translationHistory.slice(0, 10);
    renderHistory();
    if (res.model && res.model !== state.activeModel) refreshStatus();
    showToast("翻译完成");
  } catch (err) {
    out.classList.remove("is-loading");
    out.innerHTML = `<span style="color:var(--danger)">翻译失败：${escapeHtml(err.message)}</span>`;
    $("outputState").textContent = "失败";
    showToast(err.message, true);
  } finally {
    setBusy(btn, false);
  }
}

async function switchDirection(dir) {
  if (dir === state.uiDirection) return;
  state.uiDirectionTouched = true;
  state.uiDirection = dir;
  await ensureDirectionModel(dir);
  setUiDirection(dir);
}

// ── Wire up events ──────────────────────────────────────────────────────

$("loadDatasetButton").addEventListener("click", loadDataset);
$("loadDatasetTopButton")?.addEventListener("click", loadDataset);
$("datasetPath").addEventListener("keydown", e => { if (e.key === "Enter") loadDataset(); });

["configForm"].forEach(id => $(id)?.addEventListener("submit", e => e.preventDefault()));
document.querySelectorAll("[data-action='save-config']").forEach(b => b.addEventListener("click", saveConfig));
$("resetConfigButton")?.addEventListener("click", () => { fillConfig(DEFAULT_CONFIG); updateConfigSummary(); showToast("已恢复默认"); });
$("configForm")?.addEventListener("input", updateConfigSummary);

$("startTrainingButton").addEventListener("click", startTraining);
$("stopTrainingButton").addEventListener("click", stopTraining);
$("saveHyperParamsButton")?.addEventListener("click", saveHyperParams);
$("clearLogsButton")?.addEventListener("click", () => { if (state.training.logs) state.training.logs = []; renderTraining(); });

$("evaluateButton").addEventListener("click", runEvaluate);
$("refreshModelsButton")?.addEventListener("click", refreshModels);

$("translateButton").addEventListener("click", doTranslate);
$("inferenceInput").addEventListener("input", updateInferenceCount);
$("inferenceInput").addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); doTranslate(); }
});
$("clearInputBtn").addEventListener("click", () => {
  $("inferenceInput").value = ""; state.currentTranslation = ""; updateInferenceCount();
  $("inferenceOutput").innerHTML = '<span class="trans-placeholder">译文将显示在这里</span>';
  $("outputState").textContent = "等待输入";
  $("tokensHint").textContent = "—";
  const oovClear = $("oovNotice"); if (oovClear) oovClear.hidden = true;
  $("copyOutputBtn").disabled = true; $("inferenceInput").focus();
});
$("copyOutputBtn").addEventListener("click", async () => {
  if (!state.currentTranslation) return;
  try { await navigator.clipboard.writeText(state.currentTranslation); showToast("已复制译文"); }
  catch { showToast("复制失败，请手动选择", true); }
});
$("clearHistoryButton")?.addEventListener("click", () => { state.translationHistory = []; renderHistory(); });

$("langEnZh").addEventListener("click", () => switchDirection("en-zh"));
$("langZhEn").addEventListener("click", () => switchDirection("zh-en"));
$("swapLangBtn").addEventListener("click", () => switchDirection(state.uiDirection === "en-zh" ? "zh-en" : "en-zh"));

// ── Init ────────────────────────────────────────────────────────────────

async function init() {
  // Default to inference page (most important feature)
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.page === "inference"));
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === "page-inference"));
  $("breadcrumbCurrent").textContent = "推理预测";

  updateConfigSummary();
  $("todayLabel").textContent = new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", weekday: "short" }).format(new Date());

  // Try backend first; if it fails, show explicit instructions
  const status = await refreshStatus();
  if (!status) {
    showToast("后端未连接 — 所有功能都需要 Flask + PyTorch", true);
  } else {
    showToast("后端已连接，所有功能可用");
  }
}

init();
