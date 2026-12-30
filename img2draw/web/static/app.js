/* Img2Draw Studio Frontend — Live GPU Trajectory Playback & Inspector */
const state = {
  result: null,
  bgImg: null,
  samples: { pages: [], val_lines: [] },
  activeSampleTab: "pages",
  playing: false,
  progress: 1.0,        // 0..1 across total_duration_ms
  lastFrameTs: 0,
  hoverCharIdx: -1,
};

const $ = (id) => document.getElementById(id);
const canvas = $("trajCanvas");
const ctx = canvas.getContext("2d");

function setLoading(show, msg) {
  const el = $("loadingOverlay");
  if (show) {
    $("loadingText").textContent = msg || "正在 GPU 上运行 VLM + 6 步 Flow Matching 轨迹推理...";
    el.classList.remove("hidden");
  } else {
    el.classList.add("hidden");
  }
}

function timeGradientColor(frac) {
  const stops = [
    [0.0, [14, 165, 233]],
    [0.35, [16, 185, 129]],
    [0.7, [245, 158, 11]],
    [1.0, [239, 68, 68]],
  ];
  const f = Math.max(0, Math.min(1, frac));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (f <= t1) {
      const u = (f - t0) / Math.max(1e-6, t1 - t0);
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * u);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * u);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * u);
      return `rgb(${r},${g},${b})`;
    }
  }
  return "rgb(239,68,68)";
}

function drawScene() {
  const res = state.result;
  if (!res) return;

  const W = res.width;
  const H = res.height;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }

  // Clean paper backdrop + adjustable original image opacity
  const bgOp = Number($("bgOpacity").value) / 100.0;
  ctx.fillStyle = "#fafaf8";
  ctx.fillRect(0, 0, W, H);
  if (state.bgImg && bgOp > 0) {
    ctx.save();
    ctx.globalAlpha = bgOp;
    ctx.drawImage(state.bgImg, 0, 0, W, H);
    ctx.restore();
  }

  const filterMode = $("filterMode").value;
  const colorMode = $("colorMode").value;
  const showBoxes = $("showBoxes").checked;
  const showTravel = $("showTravel").checked;

  // Optional 2D character center cursor dots & recognized labels (zero bounding box detector!)
  if (showBoxes && res.chars) {
    ctx.save();
    ctx.font = "600 11px -apple-system, sans-serif";
    for (const c of res.chars) {
      if (filterMode !== "all" && c.modality !== filterMode) continue;
      const isHover = c.char_index === state.hoverCharIdx;
      const baseCol = c.modality === "printed" ? "#0284c7" : (c.modality === "symbol" ? "#10b981" : "#ea580c");
      if (c.center_px) {
        const [cx, cy] = c.center_px;
        ctx.fillStyle = isHover ? "#facc15" : baseCol;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = isHover ? 2 : 1;
        ctx.beginPath();
        ctx.arc(cx, cy, isHover ? 5.5 : 3.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      if (isHover && c.bbox_px) {
        const [x1, y1, x2, y2] = c.bbox_px;
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.0;
        ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
        ctx.fillStyle = "rgba(250,204,21,0.14)";
        ctx.fillRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
      }
      const lx = c.center_px ? c.center_px[0] + 4 : (c.bbox_px ? c.bbox_px[0] + 1 : 0);
      const ly = c.bbox_px ? Math.max(11, c.bbox_px[1] - 2) : (c.center_px ? Math.max(11, c.center_px[1] - 6) : 11);
      ctx.fillStyle = baseCol;
      ctx.fillText(c.char, lx, ly);
    }
    ctx.restore();
  }

  const strokes = (res.strokes || []).filter((s) => filterMode === "all" || s.source_type === filterMode);
  const totalDur = Math.max(1, res.total_duration_ms || 1);
  const curTime = state.progress * totalDur;

  let drawnStrokes = 0;
  let prevEnd = null;
  let nibPos = null;
  let nibColor = "#0ea5e9";

  for (let idx = 0; idx < strokes.length; idx++) {
    const st = strokes[idx];
    const pts = st.points_px || [];
    if (pts.length < 2) continue;
    const tStart = st.start_time_ms ?? pts[0][3] ?? 0;
    if (tStart > curTime) break;

    // Pen-up air-travel dashed connector
    if (showTravel && prevEnd) {
      const dx = pts[0][0] - prevEnd[0];
      const dy = pts[0][1] - prevEnd[1];
      if (Math.hypot(dx, dy) > 4) {
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(prevEnd[0], prevEnd[1]);
        ctx.lineTo(pts[0][0], pts[0][1]);
        ctx.stroke();
        ctx.restore();
      }
    }

    const isHover = st.char_index === state.hoverCharIdx;
    let strokeCol = st.source_type === "printed" ? "#0284c7" : (st.source_type === "symbol" ? "#059669" : "#ea580c");
    if (colorMode === "time") {
      strokeCol = timeGradientColor(idx / Math.max(1, strokes.length - 1));
    } else if (colorMode === "ink") {
      strokeCol = st.color_hex || "#1e293b";
    }
    if (isHover) strokeCol = "#eab308";

    ctx.save();
    ctx.strokeStyle = strokeCol;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.globalAlpha = st.pen_state === "ligature" ? 0.35 : 0.96;

    // Draw stroke point-by-point up to `curTime` with pressure-modulated width!
    let lastPt = pts[0];
    for (let i = 1; i < pts.length; i++) {
      const p0 = pts[i - 1];
      const p1 = pts[i];
      const t0 = p0[3] ?? tStart;
      const t1 = p1[3] ?? t0 + 5;
      if (t0 > curTime) break;

      let ex = p1[0], ey = p1[1];
      if (t1 > curTime && t1 > t0) {
        const frac = (curTime - t0) / (t1 - t0);
        ex = p0[0] + (p1[0] - p0[0]) * frac;
        ey = p0[1] + (p1[1] - p0[1]) * frac;
      }
      const pressure = p1[2] ?? 0.8;
      const baseW = Math.max(1.2, st.base_width_px || 2.1);
      ctx.lineWidth = (isHover ? baseW * 1.45 : baseW) * (0.55 + 0.60 * pressure);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      lastPt = [ex, ey];
      if (t1 > curTime) break;
    }

    // Green pen-down start dot
    if (st.pen_state !== "ligature") {
      ctx.fillStyle = "#22c55e";
      ctx.beginPath();
      ctx.arc(pts[0][0], pts[0][1], 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    drawnStrokes++;
    prevEnd = lastPt;
    nibPos = lastPt;
    nibColor = strokeCol;
  }

  // Animated moving pen-tip cursor during playback
  if (state.playing && nibPos) {
    ctx.save();
    ctx.fillStyle = nibColor;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(nibPos[0], nibPos[1], 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  $("progressBadge").textContent = `${drawnStrokes} / ${strokes.length} 笔 · ${(curTime / 1000).toFixed(1)}s`;
}

function tick(ts) {
  if (!state.playing || !state.result) return;
  if (!state.lastFrameTs) state.lastFrameTs = ts;
  const dtMs = Math.min(80, ts - state.lastFrameTs);
  state.lastFrameTs = ts;

  const speed = Number($("speedSelect").value) || 1.0;
  const totalDur = Math.max(500, state.result.total_duration_ms || 3000);
  // Normalize playback duration so even huge pages play smoothly in ~4-10 seconds at 1x
  const effectiveDur = Math.min(12000, Math.max(1800, totalDur * 0.35));
  state.progress = Math.min(1.0, state.progress + (dtMs * speed) / effectiveDur);
  $("scrubber").value = Math.round(state.progress * 1000);
  drawScene();

  if (state.progress >= 1.0) {
    state.playing = false;
    $("btnPlayPause").textContent = "▶ 播放轨迹";
  } else {
    requestAnimationFrame(tick);
  }
}

function startPlayback(fromStart = false) {
  if (!state.result) return;
  if (fromStart || state.progress >= 0.995) {
    state.progress = 0.0;
    $("scrubber").value = 0;
  }
  state.playing = true;
  state.lastFrameTs = 0;
  $("btnPlayPause").textContent = "⏸ 暂停";
  requestAnimationFrame(tick);
}

function applyPredictionResult(data) {
  state.result = data;
  state.hoverCharIdx = -1;
  $("sourceTag").textContent = `来源: ${data.source_label || "-"} · ${data.width}×${data.height}px`;
  $("mInferMs").textContent = `${data.inference_ms} ms`;
  $("mPixelIou").textContent = `${(data.alignment_metrics.pixel_iou * 100).toFixed(1)}%`;
  $("mModSplit").textContent = `${data.printed_chars} 印 / ${data.handwritten_chars} 手 / ${data.symbol_chars || 0} 图`;
  $("mStrokes").textContent = `${data.total_strokes} 笔 / ${data.total_points} 点`;
  $("predTextBox").textContent = data.full_text || "(未检测到文字)";
  if (data.gt_text) {
    $("gtTextRow").style.display = "flex";
    $("gtTextBox").textContent = data.gt_text;
  } else {
    $("gtTextRow").style.display = "none";
  }

  // Populate Raw VLM Token Inspector (step-by-step BPE tokens + IDs + gate + hover highlight!)
  const rawToks = data.raw_tokens || [];
  const rawIds = data.raw_token_ids || [];
  const netRes = data.net_resolution ? `${data.net_resolution[0]}×${data.net_resolution[1]}` : `${data.width}×${data.height}`;
  $("tabBtnRawTok").textContent = `原始 Token (${rawIds.length})`;
  $("rawTokMeta").textContent = `推理尺寸: ${netRes} · 原始 BPE 步数: ${rawToks.length} · 输出 IDs: ${rawIds.length} · 落笔字符: ${(data.chars || []).length}`;
  $("rawDecodedBox").textContent = data.raw_decoded || data.full_text || "(空)";
  $("rawIdsBox").textContent = JSON.stringify(rawIds);

  const chipsWrap = $("rawTokenChips");
  chipsWrap.innerHTML = "";
  if (!rawToks.length) {
    chipsWrap.innerHTML = '<span class="muted">暂无原始 Token 数据</span>';
  } else {
    rawToks.forEach((rt) => {
      const chip = document.createElement("span");
      let cls = "tok-chip ";
      if (rt.kind === "ink") {
        cls += rt.modality === "printed" ? "tok-printed" : (rt.modality === "symbol" ? "tok-sym" : "tok-hw");
      } else if (rt.kind === "byte_prefix") {
        cls += "tok-byte";
      } else if (rt.kind === "eos") {
        cls += "tok-eos";
      } else {
        cls += "tok-meta";
      }
      chip.className = cls;
      const dispRaw = rt.kind === "newline" ? "\\n" : (rt.kind === "eos" ? "⟨EOS⟩" : (rt.piece || rt.char || ""));
      const disp = dispRaw.replace(/\n/g, "\\n").replace(/\t/g, "\\t");
      chip.innerHTML = `<span class="tok-txt"></span><span class="tok-id">#${rt.token_id}</span>`;
      chip.querySelector(".tok-txt").textContent = disp || "·";
      chip.title = `step=${rt.step} | id=${rt.token_id} | kind=${rt.kind} | gate=${rt.gate} | mod=${rt.modality || "-"} | char=${rt.char || "-"}`;
      if (rt.char_index >= 0) {
        chip.style.cursor = "pointer";
        chip.addEventListener("mouseenter", () => { state.hoverCharIdx = rt.char_index; drawScene(); });
        chip.addEventListener("mouseleave", () => { state.hoverCharIdx = -1; drawScene(); });
      }
      chipsWrap.appendChild(chip);
    });
  }

  // Populate per-character inspector table
  const tbody = $("charTableBody");
  tbody.innerHTML = "";
  (data.chars || []).forEach((c) => {
    const tr = document.createElement("tr");
    const modCls = c.modality === "printed" ? "badge-printed" : (c.modality === "symbol" ? "badge-sym" : "badge-hw");
    const modTxt = c.modality === "printed" ? "印刷" : (c.modality === "symbol" ? "图/标" : "手写");
    tr.innerHTML = `
      <td>${c.char_index + 1}</td>
      <td><b>${c.char}</b></td>
      <td><span class="badge-mod ${modCls}">${modTxt}</span></td>
      <td>${c.stroke_count}</td>
      <td>${(c.confidence * 100).toFixed(0)}%</td>
    `;
    tr.addEventListener("mouseenter", () => { state.hoverCharIdx = c.char_index; drawScene(); });
    tr.addEventListener("mouseleave", () => { state.hoverCharIdx = -1; drawScene(); });
    tbody.appendChild(tr);
  });

  const img = new Image();
  img.onload = () => {
    state.bgImg = img;
    startPlayback(true);
  };
  img.src = data.image_data_url;
}

async function runPredictSample(kind, id) {
  setLoading(true, `正在推理 ${kind}:${id} ...`);
  try {
    const fd = new FormData();
    fd.append("sample_kind", kind);
    fd.append("sample_id", id);
    fd.append("flow_steps", $("flowSteps").value);
    fd.append("force_single_line", $("forceSingleLine").checked ? "true" : "false");
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await r.text());
    applyPredictionResult(await r.json());
  } catch (e) {
    alert("推理失败: " + e.message);
  } finally {
    setLoading(false);
  }
}

async function runPredictFile(file) {
  setLoading(true, `正在上传并推理 ${file.name} ...`);
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("flow_steps", $("flowSteps").value);
    fd.append("force_single_line", $("forceSingleLine").checked ? "true" : "false");
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await r.text());
    applyPredictionResult(await r.json());
  } catch (e) {
    alert("上传推理失败: " + e.message);
  } finally {
    setLoading(false);
  }
}

async function runGenerateAndPredict(mode) {
  setLoading(true, mode === "page" ? "正在现场生成整页混排试卷并推理..." : "正在现场合成混排单行并推理...");
  try {
    const fd = new FormData();
    fd.append("mode", mode);
    fd.append("printed_text", $("customPrinted").value);
    fd.append("handwritten_text", $("customHw").value);
    fd.append("flow_steps", $("flowSteps").value);
    const r = await fetch("/api/generate-and-predict", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await r.text());
    applyPredictionResult(await r.json());
  } catch (e) {
    alert("生成推理失败: " + e.message);
  } finally {
    setLoading(false);
  }
}

function renderSamplesList() {
  const listEl = $("sampleList");
  const items = state.activeSampleTab === "pages" ? state.samples.pages : state.samples.val_lines;
  if (!items || !items.length) {
    listEl.innerHTML = '<div class="muted">暂无样本</div>';
    return;
  }
  listEl.innerHTML = "";
  items.forEach((it) => {
    const div = document.createElement("div");
    div.className = "sample-item";
    div.innerHTML = `<div class="s-title">${it.label}</div><div class="s-sub">${it.text_preview || ""}</div>`;
    div.addEventListener("click", () => {
      document.querySelectorAll(".sample-item").forEach((x) => x.classList.remove("active"));
      div.classList.add("active");
      runPredictSample(it.kind, it.id);
    });
    listEl.appendChild(div);
  });
}

function renderLossSvgChart(epochs) {
  if (!epochs || !epochs.length) return '<div class="muted">暂无训练日志</div>';
  const W = 285, H = 165, padL = 32, padR = 12, padT = 14, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  const losses = epochs.map((e) => e.train?.loss ?? 0);
  const isZeroBox = epochs.some((e) => e.train && e.train.center_err_px !== undefined);
  const secVals = isZeroBox
    ? epochs.map((e) => e.train?.center_err_px ?? 0)
    : epochs.map((e) => e.train?.box_iou ?? 0);
  const maxL = Math.max(1.0, ...losses);
  const maxS = isZeroBox ? Math.max(10.0, ...secVals) : 1.0;

  const toX = (i) => padL + (epochs.length <= 1 ? cw / 2 : (i / (epochs.length - 1)) * cw);
  const toYL = (v) => padT + ch * (1 - v / maxL);
  const toYS = (v) => padT + ch * (1 - Math.max(0, Math.min(1, v / maxS)));

  const pathL = losses.map((v, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toYL(v).toFixed(1)}`).join(" ");
  const pathS = secVals.map((v, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toYS(v).toFixed(1)}`).join(" ");
  const secLabel = isZeroBox
    ? `CenterErr (${secVals[secVals.length - 1].toFixed(1)}px)`
    : `Box IoU (${(secVals[secVals.length - 1] * 100).toFixed(1)}%)`;

  return `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      <line x1="${padL}" y1="${padT + ch}" x2="${W - padR}" y2="${padT + ch}" stroke="#334155" stroke-width="1"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ch}" stroke="#334155" stroke-width="1"/>
      <path d="${pathL}" fill="none" stroke="#f97316" stroke-width="2.2"/>
      <path d="${pathS}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>
      <text x="${padL + 4}" y="11" fill="#f97316" font-size="10">Total Loss (${losses[losses.length - 1].toFixed(2)})</text>
      <text x="${W - 122}" y="11" fill="#38bdf8" font-size="10">${secLabel}</text>
      <text x="${padL}" y="${H - 6}" fill="#64748b" font-size="10">Ep 1</text>
      <text x="${W - 38}" y="${H - 6}" fill="#64748b" font-size="10">Ep ${epochs.length}</text>
    </svg>
  `;
}

async function init() {
  // Status & Backbone Info
  const st = await (await fetch("/api/status")).json();
  $("pillBackbone").textContent = `VLM: ${st.active_backbone}`;
  $("pillGpu").textContent = `${st.gpu_name} (${st.vram_gb}GB)`;
  $("pillParams").textContent = `Total ${st.total_params_m}M · Trainable ${st.adapter_and_heads_m}M`;

  $("backboneInfo").innerHTML = `
    <div class="kv-row"><span class="kv-k">当前 VLM 骨架</span><span class="kv-v">${st.active_backbone}</span></div>
    <div class="kv-row"><span class="kv-k">已注册可替换骨架</span><span class="kv-v">${st.registered_backbones.join(", ")}</span></div>
    <div class="kv-row"><span class="kv-k">3D 笔尖维度</span><span class="kv-v">${st.pen3d_points} × 4 [ux,uy,z,dt] · 零框整图端到端</span></div>
    <div class="kv-row"><span class="kv-k">Checkpoint</span><span class="kv-v">${st.checkpoint}</span></div>
  `;

  // Training & Eval Curves
  const tr = await (await fetch("/api/training")).json();
  const epochs = tr.training_history?.epochs || [];
  $("lossChartWrap").innerHTML = renderLossSvgChart(epochs);

  const ev = tr.eval_summary || {};
  const lm = ev.line_metrics || {};
  if (lm.num_samples) {
    const locRow = lm.mean_center_err_px !== undefined
      ? `<div class="kv-row"><span class="kv-k">2D 中心光标误差</span><span class="kv-v">${lm.mean_center_err_px.toFixed(2)}px (中位 ${lm.median_center_err_px.toFixed(2)}px)</span></div>`
      : `<div class="kv-row"><span class="kv-k">字符框平均 IoU</span><span class="kv-v">${((lm.mean_box_iou || 0) * 100).toFixed(1)}%</span></div>`;
    $("evalSummaryWrap").innerHTML = `
      <div class="kv-row"><span class="kv-k">验证集字符准确率</span><span class="kv-v">${(lm.char_acc * 100).toFixed(1)}% (CER ${(lm.cer * 100).toFixed(2)}%)</span></div>
      ${locRow}
      <div class="kv-row"><span class="kv-k">印刷/手写模态分类</span><span class="kv-v">${(lm.modality_acc * 100).toFixed(1)}%</span></div>
      <div class="kv-row"><span class="kv-k">验证集像素对齐 IoU</span><span class="kv-v">${(lm.mean_pixel_iou * 100).toFixed(1)}%</span></div>
      <div class="kv-row"><span class="kv-k">整页混排平均 CER</span><span class="kv-v">${((ev.mean_page_cer || 0) * 100).toFixed(2)}%</span></div>
      <div class="kv-row"><span class="kv-k">整页混排像素 IoU</span><span class="kv-v">${((ev.mean_page_pixel_iou || 0) * 100).toFixed(1)}%</span></div>
    `;
  } else if (epochs.length) {
    const lastVal = [...epochs].reverse().find((e) => e.val && e.val.num_samples)?.val;
    if (lastVal) {
      const locVal = lastVal.mean_center_err_px !== undefined
        ? `${lastVal.mean_center_err_px.toFixed(2)}px`
        : `${((lastVal.mean_box_iou || 0) * 100).toFixed(1)}%`;
      $("evalSummaryWrap").innerHTML = `
        <div class="kv-row"><span class="kv-k">最近验证 CharAcc</span><span class="kv-v">${(lastVal.char_acc * 100).toFixed(1)}%</span></div>
        <div class="kv-row"><span class="kv-k">定位 / ModAcc</span><span class="kv-v">${locVal} / ${(lastVal.modality_acc * 100).toFixed(1)}%</span></div>
        <div class="kv-row"><span class="kv-k">Pixel IoU</span><span class="kv-v">${(lastVal.mean_pixel_iou * 100).toFixed(1)}%</span></div>
      `;
    }
  }

  // Samples
  state.samples = await (await fetch("/api/samples")).json();
  renderSamplesList();

  // Auto-run first full-page mixed exam sample on startup!
  if (state.samples.pages.length > 0) {
    const first = state.samples.pages[0];
    runPredictSample("page", first.id);
  } else if (state.samples.val_lines.length > 0) {
    const first = state.samples.val_lines[0];
    runPredictSample("val", first.id);
  }
}

// Event wiring
$("flowSteps").addEventListener("input", (e) => { $("stepsVal").textContent = e.target.value; });
$("btnPlayPause").addEventListener("click", () => {
  if (state.playing) {
    state.playing = false;
    $("btnPlayPause").textContent = "▶ 播放轨迹";
  } else {
    startPlayback(false);
  }
});
$("btnReplay").addEventListener("click", () => startPlayback(true));
$("scrubber").addEventListener("input", (e) => {
  state.playing = false;
  $("btnPlayPause").textContent = "▶ 播放轨迹";
  state.progress = Number(e.target.value) / 1000.0;
  drawScene();
});
["bgOpacity", "filterMode", "colorMode", "showBoxes", "showTravel"].forEach((id) => {
  $(id).addEventListener("input", drawScene);
  $(id).addEventListener("change", drawScene);
});

$("btnGenLine").addEventListener("click", () => runGenerateAndPredict("line"));
$("btnGenPage").addEventListener("click", () => runGenerateAndPredict("page"));

const dz = $("dropzone");
$("fileInput").addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    runPredictFile(e.target.files[0]);
    e.target.value = "";
  }
});
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault(); dz.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) runPredictFile(e.dataTransfer.files[0]);
});

// Global clipboard image paste (Ctrl+V / Cmd+V anywhere on page — works on HTTP LAN IPs too!)
window.addEventListener("paste", (e) => {
  const cd = e.clipboardData || window.clipboardData;
  if (!cd) return;
  let imgFile = null;
  if (cd.items) {
    for (const item of cd.items) {
      if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
        imgFile = item.getAsFile();
        break;
      }
    }
  }
  if (!imgFile && cd.files && cd.files.length > 0) {
    for (const f of cd.files) {
      if (f.type && f.type.startsWith("image/")) {
        imgFile = f;
        break;
      }
    }
  }
  if (!imgFile) return;
  e.preventDefault();
  const ext = (imgFile.type && imgFile.type.split("/")[1]) ? imgFile.type.split("/")[1].replace("jpeg", "jpg") : "png";
  const namedFile = new File([imgFile], `clipboard_${Date.now()}.${ext}`, {
    type: imgFile.type || "image/png",
  });
  dz.classList.add("dragover");
  setTimeout(() => dz.classList.remove("dragover"), 360);
  runPredictFile(namedFile);
});

document.querySelectorAll(".tab-mini").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-mini").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.activeSampleTab = btn.dataset.tab;
    renderSamplesList();
  });
});

document.querySelectorAll(".tab-right").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-right").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".rtab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`rtab-${btn.dataset.rtab}`).classList.add("active");
  });
});

function downloadBlob(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("btnDownloadJson").addEventListener("click", () => {
  if (!state.result) return;
  const { image_data_url, svg, ...clean } = state.result;
  downloadBlob(JSON.stringify(clean, null, 2), "trajectories_pred.json", "application/json");
});
$("btnDownloadSvg").addEventListener("click", () => {
  if (!state.result || !state.result.svg) return;
  downloadBlob(state.result.svg, "trajectories_pred.svg", "image/svg+xml");
});
function copyTextSafe(txt, btnEl) {
  const done = () => {
    const old = btnEl.textContent;
    btnEl.textContent = "已复制 ✓";
    setTimeout(() => { btnEl.textContent = old; }, 1200);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(done).catch(() => {
      const ta = document.createElement("textarea");
      ta.value = txt; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); document.body.removeChild(ta); done();
    });
  } else {
    const ta = document.createElement("textarea");
    ta.value = txt; document.body.appendChild(ta); ta.select();
    document.execCommand("copy"); document.body.removeChild(ta); done();
  }
}
$("btnCopyRawText").addEventListener("click", (e) => {
  if (!state.result) return;
  copyTextSafe(state.result.raw_decoded || state.result.full_text || "", e.currentTarget);
});
$("btnCopyRawIds").addEventListener("click", (e) => {
  if (!state.result) return;
  copyTextSafe(JSON.stringify(state.result.raw_token_ids || []), e.currentTarget);
});

init();
