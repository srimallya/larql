const state = {
  models: [],
  currentModel: null,
  stats: null,
};

const $ = (id) => document.getElementById(id);

function formatInt(value) {
  return new Intl.NumberFormat().format(value);
}

function formatBytes(value) {
  if (!value && value !== 0) return "n/a";
  const units = ["B", "KB", "MB", "GB"];
  let size = value;
  let unit = units[0];
  for (const next of units) {
    unit = next;
    if (size < 1024 || next === units.at(-1)) break;
    size /= 1024;
  }
  return `${size.toFixed(size >= 10 || unit === "B" ? 0 : 1)} ${unit}`;
}

function currentBase() {
  return state.currentModel?.path || "/v1";
}

async function api(path, options = {}) {
  const response = await fetch(`${currentBase()}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await response.text();
  const data = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new Error(data.error || `${response.status} ${response.statusText}`);
  }
  return data;
}

function showLoading(targetId) {
  const target = $(targetId);
  target.innerHTML = `<div class="loading">Working…</div>`;
}

function showError(targetId, error) {
  const target = $(targetId);
  target.innerHTML = `<div class="empty">${error.message}</div>`;
}

function renderStatusStrip(stats) {
  $("status-strip").innerHTML = [
    ["Model", stats.model],
    ["Layers", stats.layers],
    ["Features", formatInt(stats.features)],
    ["Inference", stats.loaded?.inference ? "enabled" : "off"],
  ]
    .map(([label, value]) => `
      <div class="chip">
        <span class="chip-label">${label}</span>
        <span class="chip-value">${value}</span>
      </div>
    `)
    .join("");
}

function renderSetupCommand() {
  const command = [
    "# Starting from a GGUF like models/gemma-4-E4B-it-Q4_K_M.gguf",
    "cargo run --release -p larql-cli -- convert gguf-to-vindex models/gemma-4-E4B-it-Q4_K_M.gguf -o output/gemma-4-e4b-it.vindex --f16",
    "cargo run --release -p larql-cli -- serve output/gemma-4-e4b-it.vindex --port 8080 --cors",
  ].join("\n");
  $("setup-command").textContent = command;
}

function renderStats(stats) {
  state.stats = stats;
  renderStatusStrip(stats);
  renderSetupCommand();
  const memory = stats.memory_estimate || {};
  const attention = stats.attention || {};
  $("stats-grid").innerHTML = [
    ["Family", stats.family],
    ["Extract Level", stats.extract_level],
    ["Hidden Size", formatInt(stats.hidden_size)],
    ["Vocab Size", formatInt(stats.vocab_size)],
    ["Features / Layer", formatInt(stats.features_per_layer)],
    ["Head Dim", attention.head_dim ?? "n/a"],
    ["KV Heads", attention.num_kv_heads ?? "n/a"],
    ["KV / Token", formatBytes(memory.kv_bytes_per_token_fp16)],
    ["Residual / Token", formatBytes(memory.residual_bytes_per_token_f32)],
    ["Compression", memory.kv_to_residual_ratio ? `${memory.kv_to_residual_ratio}x` : "n/a"],
  ]
    .map(([label, value]) => `
      <div class="metric">
        <div class="metric-label">${label}</div>
        <div class="metric-value">${value}</div>
      </div>
    `)
    .join("");
}

function renderPredictionTable(predictions) {
  return `
    <div class="list">
      ${predictions
        .map(
          (item, index) => `
          <div class="list-item">
            <div class="trace-layer-header">
              <strong>#${index + 1} ${item.token}</strong>
              <span>${(item.probability * 100).toFixed(2)}%</span>
            </div>
          </div>
        `,
        )
        .join("")}
    </div>
  `;
}

function renderInference(data) {
  const target = $("infer-result");
  if (data.mode === "walk" || data.mode === "dense") {
    target.innerHTML = `
      <div class="mini-table">
        <div class="mini-cell"><div class="label">Mode</div><div class="value">${data.mode}</div></div>
        <div class="mini-cell"><div class="label">Latency</div><div class="value">${data.latency_ms} ms</div></div>
      </div>
      ${renderPredictionTable(data.predictions || [])}
    `;
    return;
  }
  target.innerHTML = `
    <div class="mini-table">
      <div class="mini-cell"><div class="label">Walk</div><div class="value">${data.walk_ms} ms</div></div>
      <div class="mini-cell"><div class="label">Dense</div><div class="value">${data.dense_ms} ms</div></div>
      <div class="mini-cell"><div class="label">Total</div><div class="value">${data.latency_ms} ms</div></div>
    </div>
    <div class="trace-grid">
      <div>
        <p class="chart-label">Walk</p>
        ${renderPredictionTable(data.walk || [])}
      </div>
      <div>
        <p class="chart-label">Dense</p>
        ${renderPredictionTable(data.dense || [])}
      </div>
    </div>
  `;
}

function renderWalk(data) {
  const grouped = new Map();
  for (const hit of data.hits || []) {
    if (!grouped.has(hit.layer)) grouped.set(hit.layer, []);
    grouped.get(hit.layer).push(hit);
  }
  $("walk-result").innerHTML = `
    <div class="mini-table">
      <div class="mini-cell"><div class="label">Prompt</div><div class="value">${data.prompt}</div></div>
      <div class="mini-cell"><div class="label">Latency</div><div class="value">${data.latency_ms} ms</div></div>
      <div class="mini-cell"><div class="label">Hits</div><div class="value">${data.hits?.length || 0}</div></div>
    </div>
    <div class="list">
      ${Array.from(grouped.entries())
        .map(
          ([layer, hits]) => `
          <div class="trace-layer">
            <div class="trace-layer-header">
              <strong>Layer ${layer}</strong>
              <span>${hits.length} hits</span>
            </div>
            ${hits
              .map(
                (hit) => `
                <div class="edge-item">
                  <div class="trace-layer-header">
                    <span>F${hit.feature} → ${hit.target}</span>
                    <span>${hit.gate_score}</span>
                  </div>
                </div>
              `,
              )
              .join("")}
          </div>
        `,
        )
        .join("")}
    </div>
  `;
}

function renderDescribe(data) {
  $("describe-result").innerHTML = `
    <div class="mini-table">
      <div class="mini-cell"><div class="label">Entity</div><div class="value">${data.entity}</div></div>
      <div class="mini-cell"><div class="label">Edges</div><div class="value">${data.edges?.length || 0}</div></div>
      <div class="mini-cell"><div class="label">Latency</div><div class="value">${data.latency_ms} ms</div></div>
    </div>
    <div class="list">
      ${(data.edges || [])
        .map(
          (edge) => `
          <div class="edge-item">
            <div class="trace-layer-header">
              <strong>${edge.relation || "edge"} → ${edge.target}</strong>
              <span>L${edge.layer}</span>
            </div>
            <div>${edge.source || "raw"} · gate ${edge.gate_score}</div>
          </div>
        `,
        )
        .join("")}
    </div>
  `;
}

function renderExplain(data) {
  $("explain-result").innerHTML = `
    <div class="mini-table">
      <div class="mini-cell"><div class="label">Latency</div><div class="value">${data.latency_ms} ms</div></div>
      <div class="mini-cell"><div class="label">Predictions</div><div class="value">${data.predictions?.[0]?.token || "n/a"}</div></div>
      <div class="mini-cell"><div class="label">Layers</div><div class="value">${data.trace?.length || 0}</div></div>
    </div>
    <div class="trace-grid">
      <div>
        <p class="chart-label">Top Predictions</p>
        ${renderPredictionTable(data.predictions || [])}
      </div>
      <div class="list">
        ${(data.trace || [])
          .map(
            (layer) => `
            <div class="trace-layer">
              <div class="trace-layer-header">
                <strong>Layer ${layer.layer}</strong>
                ${layer.lens ? `<span>${layer.lens.token} ${(layer.lens.probability * 100).toFixed(1)}%</span>` : ""}
              </div>
              ${(layer.features || [])
                .map(
                  (feature) => `
                  <div class="edge-item">
                    <div class="trace-layer-header">
                      <span>F${feature.feature} → ${feature.top_token}</span>
                      <span>${feature.gate_score}</span>
                    </div>
                    <div>${feature.relation || "unlabelled"} · ${feature.top_tokens.join(", ")}</div>
                  </div>
                `,
                )
                .join("")}
              ${
                layer.attention
                  ? `<div class="badge">attends ${layer.attention.map((item) => item.token).join(", ")}</div>`
                  : ""
              }
            </div>
          `,
          )
          .join("")}
      </div>
    </div>
  `;
}

function makeLineChart(series, options = {}) {
  const width = 720;
  const height = 260;
  const pad = 28;
  const flattened = series.flatMap((item) => item.values);
  const max = Math.max(...flattened, 1);
  const min = Math.min(...flattened, 0);
  const range = Math.max(max - min, 1e-6);
  const count = Math.max(series[0]?.values.length || 1, 1);

  const x = (index) => pad + (index / Math.max(count - 1, 1)) * (width - pad * 2);
  const y = (value) => height - pad - ((value - min) / range) * (height - pad * 2);

  const paths = series
    .map((item) => {
      const points = item.values.map((value, index) => `${x(index)},${y(value)}`).join(" ");
      return `<polyline fill="none" stroke="${item.color}" stroke-width="3" points="${points}" />`;
    })
    .join("");

  const guides = Array.from({ length: 4 }, (_, i) => {
    const gy = pad + (i / 3) * (height - pad * 2);
    return `<line x1="${pad}" x2="${width - pad}" y1="${gy}" y2="${gy}" stroke="rgba(255,255,255,0.08)" />`;
  }).join("");

  return `
    <div class="chart">
      <p class="chart-label">${options.label || ""}</p>
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${options.label || "chart"}">
        ${guides}
        ${paths}
      </svg>
      <div class="legend">
        ${series
          .map(
            (item) => `<span><i style="background:${item.color}"></i>${item.label}</span>`,
          )
          .join("")}
      </div>
    </div>
  `;
}

function renderHeatmap(rows) {
  if (!rows?.length) return "";
  const max = Math.max(
    ...rows.flatMap((row) => row.layers.map((layer) => layer.residual_norm)),
    1,
  );
  return `
    <div class="heatmap">
      ${rows
        .map((row) => `
          <div class="heatmap-row">
            <div><strong>${row.position}</strong> ${row.token}</div>
            <div class="heatmap-bars">
              ${row.layers
                .map((layer) => {
                  const opacity = Math.max(layer.residual_norm / max, 0.08);
                  return `<div class="heatmap-bar" title="L${layer.layer}: ${layer.residual_norm}" style="opacity:${opacity}"></div>`;
                })
                .join("")}
            </div>
          </div>
        `)
        .join("")}
    </div>
  `;
}

function renderTrace(data) {
  const tokenStrip = `
    <div class="token-strip">
      ${(data.tokens || [])
        .map(
          (token) => `
          <div class="token">
            <small>${token.position}</small>
            ${token.token}
          </div>
        `,
        )
        .join("")}
    </div>
  `;

  const memory = data.memory_estimate || {};
  const summary = data.layers || [];
  const layerLabels = summary.map((item) => `L${item.layer}`);
  const normChart = summary.length
    ? makeLineChart(
        [
          { label: "Residual", color: "#fb923c", values: summary.map((item) => item.residual_norm) },
          { label: "Attention", color: "#60a5fa", values: summary.map((item) => item.attn_delta_norm) },
          { label: "FFN", color: "#f472b6", values: summary.map((item) => item.ffn_delta_norm) },
        ],
        { label: `Layer norms across ${layerLabels.length} checkpoints` },
      )
    : "";

  const answerChart = data.answer_trajectory?.length
    ? makeLineChart(
        [
          {
            label: data.answer || "answer",
            color: "#86efac",
            values: data.answer_trajectory.map((item) => item.prob * 100),
          },
        ],
        { label: `Answer probability for ${data.answer}` },
      )
    : `<div class="chart"><p class="chart-label">Answer trajectory</p><div class="hint">Provide a single-token answer target to plot rank and probability.</div></div>`;

  $("trace-result").innerHTML = `
    ${tokenStrip}
    <div class="kv-grid mini-table">
      <div class="mini-cell"><div class="label">Tokens</div><div class="value">${data.token_count}</div></div>
      <div class="mini-cell"><div class="label">KV / Prompt</div><div class="value">${formatBytes(memory.total_kv_bytes_for_prompt)}</div></div>
      <div class="mini-cell"><div class="label">Residual / Prompt</div><div class="value">${formatBytes(memory.total_residual_bytes_for_prompt)}</div></div>
      <div class="mini-cell"><div class="label">Ratio</div><div class="value">${memory.kv_to_residual_ratio || "n/a"}x</div></div>
      <div class="mini-cell"><div class="label">Latency</div><div class="value">${data.latency_ms} ms</div></div>
    </div>
    <div class="trace-grid">
      <div>
        ${normChart}
        ${answerChart}
      </div>
      <div class="list">
        ${summary
          .map(
            (layer) => `
            <div class="trace-layer">
              <div class="trace-layer-header">
                <strong>L${layer.layer}</strong>
                <span class="badge ${layer.band}">${layer.band}</span>
              </div>
              <div>Top1 ${layer.top1_token} · ${(layer.top1_prob * 100).toFixed(2)}%</div>
              <div>Residual ${layer.residual_norm} · Attention ${layer.attn_delta_norm} · FFN ${layer.ffn_delta_norm}</div>
            </div>
          `,
          )
          .join("")}
      </div>
    </div>
    ${
      data.attention?.length
        ? `<div class="list">
            ${data.attention
              .map(
                (item) => `
                <div class="trace-layer">
                  <div class="trace-layer-header">
                    <strong>Attention L${item.layer}</strong>
                    <span class="badge ${item.band}">${item.band}</span>
                  </div>
                  <div>${(item.top_tokens || []).map((tok) => `${tok.token} (${(tok.weight * 100).toFixed(1)}%)`).join(" · ")}</div>
                </div>
              `,
              )
              .join("")}
          </div>`
        : ""
    }
    ${
      data.position_heatmap?.length
        ? `<div class="chart"><p class="chart-label">All-position residual heatmap</p>${renderHeatmap(data.position_heatmap)}</div>`
        : ""
    }
  `;
}

function appendStream(text) {
  const log = $("stream-log");
  log.textContent += `${text}\n`;
  log.scrollTop = log.scrollHeight;
}

function streamUrl() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  if (state.models.length > 1) {
    appendStream("Streaming is only wired for single-model serving right now.");
  }
  return `${proto}://${window.location.host}/v1/stream`;
}

async function loadModels() {
  const data = await fetch("/v1/models").then((res) => res.json());
  state.models = data.models || [];
  const select = $("model-select");
  select.innerHTML = state.models
    .map((model) => `<option value="${model.id}">${model.id}</option>`)
    .join("");
  state.currentModel = state.models[0] || null;
  select.addEventListener("change", async (event) => {
    state.currentModel = state.models.find((model) => model.id === event.target.value) || state.models[0] || null;
    await refreshStats();
  });
}

async function refreshStats() {
  if (!state.currentModel) return;
  const stats = await api("/stats");
  renderStats(stats);
}

function bindForm(formId, targetId, submitter) {
  $(formId).addEventListener("submit", async (event) => {
    event.preventDefault();
    showLoading(targetId);
    try {
      await submitter();
    } catch (error) {
      showError(targetId, error);
    }
  });
}

async function main() {
  await loadModels();
  await refreshStats();

  $("refresh-stats").addEventListener("click", refreshStats);

  bindForm("infer-form", "infer-result", async () => {
    const data = await api("/infer", {
      method: "POST",
      body: JSON.stringify({
        prompt: $("infer-prompt").value,
        top: Number($("infer-top").value),
        mode: $("infer-mode").value,
      }),
    });
    renderInference(data);
  });

  bindForm("walk-form", "walk-result", async () => {
    const params = new URLSearchParams({
      prompt: $("walk-prompt").value,
      top: $("walk-top").value,
    });
    if ($("walk-layers").value.trim()) params.set("layers", $("walk-layers").value.trim());
    const data = await fetch(`${currentBase()}/walk?${params.toString()}`).then(async (response) => {
      const text = await response.text();
      const json = text ? JSON.parse(text) : {};
      if (!response.ok) throw new Error(json.error || response.statusText);
      return json;
    });
    renderWalk(data);
  });

  bindForm("describe-form", "describe-result", async () => {
    const params = new URLSearchParams({
      entity: $("describe-entity").value,
      band: $("describe-band").value,
      limit: $("describe-limit").value,
    });
    const data = await fetch(`${currentBase()}/describe?${params.toString()}`).then(async (response) => {
      const text = await response.text();
      const json = text ? JSON.parse(text) : {};
      if (!response.ok) throw new Error(json.error || response.statusText);
      return json;
    });
    renderDescribe(data);
  });

  bindForm("explain-form", "explain-result", async () => {
    const data = await api("/explain-infer", {
      method: "POST",
      body: JSON.stringify({
        prompt: $("explain-prompt").value,
        top: Number($("explain-top").value),
        per_layer: Number($("explain-per-layer").value),
        band: $("explain-band").value,
        with_attention: $("explain-attention").checked,
      }),
    });
    renderExplain(data);
  });

  bindForm("trace-form", "trace-result", async () => {
    const data = await api("/trace", {
      method: "POST",
      body: JSON.stringify({
        prompt: $("trace-prompt").value,
        mode: $("trace-mode").value,
        positions: $("trace-positions").value,
        answer: $("trace-answer").value.trim() || undefined,
        with_attention: $("trace-attention").checked,
      }),
    });
    renderTrace(data);
  });

  $("stream-log").textContent = "Awaiting stream request…\n";
  $("stream-form").addEventListener("submit", (event) => {
    event.preventDefault();
    $("stream-log").textContent = "";
    const socket = new WebSocket(streamUrl());
    socket.addEventListener("open", () => {
      appendStream("stream opened");
      const type = $("stream-type").value;
      const payload =
        type === "describe"
          ? { type, entity: $("stream-input").value, band: "all" }
          : { type, prompt: $("stream-input").value, top: 5, mode: "walk" };
      socket.send(JSON.stringify(payload));
    });
    socket.addEventListener("message", (message) => appendStream(message.data));
    socket.addEventListener("close", () => appendStream("stream closed"));
    socket.addEventListener("error", () => appendStream("stream error"));
  });
}

main().catch((error) => {
  $("stream-log").textContent = error.message;
});
