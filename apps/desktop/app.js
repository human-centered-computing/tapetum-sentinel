const state = {
  tasks: [],
  models: [],
  enhancers: [],
  missions: [],
  activeMissionId: null,
  frames: [],
  detections: [],
  tracks: [],
  poolStatus: null,
  comparison: null,
  currentFrameIndex: 0,
  viewMode: "compare-enhanced",
  pollTimer: null,
};

const el = (id) => document.getElementById(id);

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

async function init() {
  await Promise.all([loadStatus(), loadEnhancers(), loadTasksAndModels(), loadMissions(), loadFeedback()]);
  bindEvents();
}

async function loadStatus() {
  try {
    const status = await apiFetch("/api/v1/system/status");
    el("pill-enhancers").textContent = `Enhancers: ${status.enhancers_registered} · Detectors: ${status.models_registered}`;
    el("pill-enhancers").classList.add("ok");
    const modePill = el("pill-mode");
    modePill.textContent = status.offline_mode ? "Offline-First Active" : "Hybrid Mode";
    modePill.classList.add("ok");
    const llmPill = el("pill-ollama");
    llmPill.textContent = status.ollama_reachable
      ? "Local LLM: Ollama Online"
      : "Local LLM: Offline RAG Ready";
    llmPill.classList.add("ok");
  } catch (_) {
    el("pill-mode").textContent = "API Error";
  }
}

async function loadEnhancers() {
  state.enhancers = await apiFetch("/api/v1/enhancers");
  const box = el("enhancer-checkboxes");
  const addSel = el("add-enhancer-select");
  box.innerHTML = "";
  addSel.innerHTML = "";
  const defaultChecked = new Set(["passthrough", "retinex_tapetum", "clahe_local_contrast", "zero_dce_curve"]);

  for (const enh of state.enhancers) {
    const lbl = document.createElement("label");
    const checked = defaultChecked.has(enh.enhancer_id) ? "checked" : "";
    lbl.innerHTML =
      `<input type="checkbox" name="enhancer_choice" value="${escapeHtml(enh.enhancer_id)}" ${checked} />` +
      `<span>${escapeHtml(enh.display_name)} <span class="badge">${escapeHtml(enh.provider)}</span></span>`;
    box.appendChild(lbl);

    const opt = document.createElement("option");
    opt.value = enh.enhancer_id;
    opt.textContent = enh.display_name;
    addSel.appendChild(opt);
  }
}

async function loadTasksAndModels() {
  const [tasks, models] = await Promise.all([
    apiFetch("/api/v1/tasks"),
    apiFetch("/api/v1/models"),
  ]);
  state.tasks = tasks;
  state.models = models;

  const select = el("task-select");
  select.innerHTML = "";
  for (const task of state.tasks) {
    const opt = document.createElement("option");
    opt.value = task.task_id;
    opt.textContent = task.display_name;
    select.appendChild(opt);
  }

  const detSelect = el("detector-select");
  detSelect.innerHTML = '<option value="">Use Active Task Model</option>';
  for (const m of state.models) {
    const opt = document.createElement("option");
    opt.value = m.model_id;
    opt.textContent = `${m.model_id} (${m.task} · ${m.framework})`;
    detSelect.appendChild(opt);
  }

  updateSelectedModelMeta();
}

function updateSelectedModelMeta() {
  const taskId = el("task-select").value;
  const overrideId = el("detector-select").value;
  const task = state.tasks.find((t) => t.task_id === taskId);
  const model = overrideId
    ? state.models.find((m) => m.model_id === overrideId)
    : task && task.model;
  if (!model) return;
  el("selected-model-meta").innerHTML =
    `<strong>Active Detector:</strong> ${escapeHtml(model.model_id)} (${escapeHtml(model.framework)})<br>` +
    `<strong>Classes:</strong> ${escapeHtml(model.classes.join(", "))}`;
}

async function loadMissions() {
  state.missions = await apiFetch("/api/v1/missions");
  const list = el("mission-list");
  list.innerHTML = "";
  if (!state.missions.length) {
    list.innerHTML = '<div class="muted small">No missions analyzed yet.</div>';
    return;
  }
  for (const m of state.missions) {
    const div = document.createElement("div");
    div.className = "list-item" + (m.mission_id === state.activeMissionId ? " active" : "");
    div.innerHTML =
      `<div><strong>${escapeHtml(m.name)}</strong> <span class="badge">${escapeHtml(m.task)}</span></div>` +
      `<div class="muted small">${m.total_frames} frames · ${m.total_detections} dets · ${m.total_tracks} tracks</div>`;
    div.onclick = () => selectMission(m.mission_id);
    list.appendChild(div);
  }
  if (!state.activeMissionId && state.missions.length) {
    await selectMission(state.missions[0].mission_id);
  }
}

async function selectMission(missionId) {
  state.activeMissionId = missionId;
  stopPolling();
  await refreshActiveMission(true);
  loadFeedback();
  highlightActiveMissionCard();
}

async function refreshActiveMission(resetFrame = false) {
  if (!state.activeMissionId) return;
  const missionId = state.activeMissionId;
  const [detail, frames, detections, tracks, poolStatus] = await Promise.all([
    apiFetch(`/api/v1/missions/${missionId}`),
    apiFetch(`/api/v1/missions/${missionId}/frames`),
    apiFetch(`/api/v1/missions/${missionId}/detections`),
    apiFetch(`/api/v1/missions/${missionId}/tracks`),
    apiFetch(`/api/v1/pool/missions/${missionId}/status`),
  ]);

  state.frames = frames;
  state.detections = detections;
  state.tracks = tracks;
  state.poolStatus = poolStatus;

  const totalFrameCount = Math.max(frames.length, poolStatus.raw_frame_count || 0);
  if (resetFrame) {
    state.currentFrameIndex = 0;
  } else {
    state.currentFrameIndex = Math.min(state.currentFrameIndex, Math.max(0, totalFrameCount - 1));
  }

  const m = detail.mission;
  el("active-mission-title").textContent = m.name;
  el("active-mission-meta").textContent =
    `Task: ${m.task} · ${totalFrameCount} frames · ` +
    `${poolStatus.enhancement_runs.length} enhancement run(s) · ` +
    `${poolStatus.detection_runs.length} detection run(s)`;

  const slider = el("frame-slider");
  slider.max = Math.max(0, totalFrameCount - 1);
  slider.value = state.currentFrameIndex;
  slider.disabled = totalFrameCount <= 1;
  el("prev-frame").disabled = totalFrameCount <= 1;
  el("next-frame").disabled = totalFrameCount <= 1;

  renderPoolStatus();
  renderTracks();
  await renderCurrentFrame();

  const anyActive =
    poolStatus.enhancement_runs.some((r) => r.status === "queued" || r.status === "running") ||
    poolStatus.detection_runs.some((r) => r.status === "queued" || r.status === "running");
  if (anyActive) {
    schedulePolling();
  } else {
    stopPolling();
  }
}

function schedulePolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(() => {
    refreshActiveMission(false).catch(() => {});
  }, 1200);
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function highlightActiveMissionCard() {
  const items = el("mission-list").querySelectorAll(".list-item");
  state.missions.forEach((m, idx) => {
    if (items[idx]) {
      items[idx].classList.toggle("active", m.mission_id === state.activeMissionId);
    }
  });
}

function renderPoolStatus() {
  const ps = state.poolStatus;
  if (!ps) return;

  const enhBox = el("pool-enhancements");
  enhBox.innerHTML = "";
  if (!ps.enhancement_runs.length) {
    enhBox.innerHTML = '<div class="muted small">Single-pass mission (no pool runs yet).</div>';
  }
  for (const r of ps.enhancement_runs) {
    const pct = r.total_frames ? Math.round((r.processed_frames / r.total_frames) * 100) : 0;
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML =
      `<div><strong>${escapeHtml(r.enhancer_name)}</strong> <span class="badge ${r.status}">${r.status}</span></div>` +
      `<div class="muted small">${r.processed_frames}/${r.total_frames} frames published to Result Pool</div>` +
      `<div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>`;
    enhBox.appendChild(div);
  }

  const detBox = el("pool-detections");
  detBox.innerHTML = "";
  if (!ps.detection_runs.length) {
    detBox.innerHTML = '<div class="muted small">No independent detection consumers yet.</div>';
  }
  for (const r of ps.detection_runs) {
    const pct = r.total_frames ? Math.round((r.processed_frames / r.total_frames) * 100) : 0;
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML =
      `<div><strong>${escapeHtml(r.detector_id)}</strong> ← <span class="badge">${escapeHtml(r.enhancer_id)}</span> <span class="badge ${r.status}">${r.status}</span></div>` +
      `<div class="muted small">${r.processed_frames}/${r.total_frames} frames · ${r.total_detections} dets · ${r.total_tracks} tracks</div>` +
      `<div class="progress-bar"><div class="progress-fill" style="width:${pct}%"></div></div>`;
    detBox.appendChild(div);
  }
}

async function renderCurrentFrame() {
  if (!state.activeMissionId) return;
  const fidx = state.currentFrameIndex;
  const totalCount = Math.max(
    state.frames.length,
    (state.poolStatus && state.poolStatus.raw_frame_count) || 0
  );
  el("frame-slider").value = fidx;
  el("frame-readout").textContent = `Frame ${fidx} / ${Math.max(0, totalCount - 1)}`;

  const compGrid = el("comparison-grid");
  const singleShell = el("single-viewer-shell");

  const comp = await apiFetch(
    `/api/v1/pool/missions/${state.activeMissionId}/compare?frame_index=${fidx}`
  );
  state.comparison = comp;

  const rf = comp.raw_frame || state.frames[fidx];
  if (rf) {
    const gps =
      rf.latitude != null && rf.longitude != null
        ? `${rf.latitude.toFixed(5)}, ${rf.longitude.toFixed(5)}`
        : "N/A";
    const alt = rf.altitude_m != null ? `${rf.altitude_m.toFixed(1)} m` : "N/A";
    el("telemetry-strip").innerHTML =
      `<span><strong>Pool Frames:</strong> ${totalCount}</span>` +
      `<span><strong>GPS:</strong> ${gps}</span>` +
      `<span><strong>Altitude:</strong> ${alt}</span>` +
      `<span><strong>Time:</strong> ${(rf.timestamp_sec || 0).toFixed(2)}s</span>`;
  }

  const hasPoolEnhancements = comp.enhancements && comp.enhancements.length > 0;
  if (
    hasPoolEnhancements &&
    (state.viewMode === "compare-enhanced" || state.viewMode === "compare-detected")
  ) {
    compGrid.classList.remove("hidden");
    singleShell.classList.add("hidden");
    compGrid.innerHTML = "";
    const tsBust = Date.now();

    for (const entry of comp.enhancements) {
      const card = document.createElement("div");
      card.className = "compare-card";
      const detRun = entry.detection_runs && entry.detection_runs[0];
      const imgUrl =
        state.viewMode === "compare-detected" && detRun && detRun.annotated_image_url
          ? `${detRun.annotated_image_url}?t=${tsBust}`
          : entry.enhanced_image_url
          ? `${entry.enhanced_image_url}?t=${tsBust}`
          : "";

      const fm = entry.frame_metrics;
      const lumaTxt = fm ? `${fm.luminance_before.toFixed(2)} → ${fm.luminance_after.toFixed(2)}` : "pending";
      const contTxt = fm ? `${fm.contrast_before.toFixed(2)} → ${fm.contrast_after.toFixed(2)}` : "pending";
      const sharpTxt = fm ? `${fm.sharpness_after.toFixed(3)}` : "—";
      const msTxt = fm ? `${fm.processing_ms.toFixed(1)} ms` : "—";
      const detTxt = detRun
        ? `${detRun.frame_detection_count} dets (avg ${(detRun.frame_avg_confidence * 100).toFixed(0)}%)`
        : "no detector yet";

      card.innerHTML =
        `<div class="compare-card-head">` +
          `<strong>${escapeHtml(entry.enhancer_name)}</strong>` +
          `<span class="badge ${entry.status}">${entry.status}</span>` +
        `</div>` +
        (imgUrl
          ? `<img src="${imgUrl}" alt="${escapeHtml(entry.enhancer_name)}" />`
          : `<div class="viewer-empty">Processing frame #${fidx}...</div>`) +
        `<div class="compare-metrics">` +
          `<span>Luma: <strong>${lumaTxt}</strong></span>` +
          `<span>Contrast: <strong>${contTxt}</strong></span>` +
          `<span>Sharpness: <strong>${sharpTxt}</strong></span>` +
          `<span>Latency: <strong>${msTxt}</strong></span>` +
          `<span style="grid-column:span 2">Detections: <strong>${escapeHtml(detTxt)}</strong></span>` +
        `</div>`;
      compGrid.appendChild(card);
    }
  } else {
    compGrid.classList.add("hidden");
    singleShell.classList.remove("hidden");
    const variant = state.viewMode === "single-original" ? "original" : "annotated";
    const fallbackUrl =
      state.frames.length > 0
        ? `/api/v1/missions/${state.activeMissionId}/frames/${fidx}/image?variant=${variant}&t=${Date.now()}`
        : comp.raw_frame
        ? `${comp.raw_frame.raw_image_url}?t=${Date.now()}`
        : "";
    if (fallbackUrl) {
      el("evidence-image").src = fallbackUrl;
    }
  }

  renderFrameDetections(fidx);
}

function renderTracks() {
  const container = el("tracks-list");
  container.innerHTML = "";
  if (!state.tracks.length) {
    container.innerHTML = '<div class="muted small">No persistent tracks synced yet.</div>';
    return;
  }
  for (const t of state.tracks) {
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML =
      `<div><strong>Track #${t.track_id}</strong> <span class="badge">${escapeHtml(t.primary_class)}</span></div>` +
      `<div class="muted small">Frames ${t.first_frame_index}–${t.last_frame_index} · ${t.detection_count} hits · avg ${t.avg_confidence.toFixed(2)}</div>`;
    div.onclick = () => jumpToFrame(t.first_frame_index);
    container.appendChild(div);
  }
}

function renderFrameDetections(frameIndex) {
  const container = el("detections-list");
  container.innerHTML = "";
  const dets = state.detections.filter((d) => d.frame_index === frameIndex);
  if (!dets.length) {
    container.innerHTML = '<div class="muted small">No detections on this frame.</div>';
    return;
  }
  for (const d of dets) {
    const div = document.createElement("div");
    div.className = "list-item";
    div.innerHTML =
      `<div><strong>${escapeHtml(d.class_name)}</strong> #${d.track_id ?? "-"} (${(d.confidence * 100).toFixed(1)}%)</div>` +
      `<div class="muted small mono">${d.detection_id} · [${d.bbox.x1.toFixed(0)},${d.bbox.y1.toFixed(0)},${d.bbox.x2.toFixed(0)},${d.bbox.y2.toFixed(0)}]</div>`;
    div.onclick = () => {
      el("fb-det-id").value = d.detection_id;
      el("fb-class").value = d.class_name;
    };
    container.appendChild(div);
  }
}

function jumpToFrame(frameIndex) {
  state.currentFrameIndex = frameIndex;
  renderCurrentFrame();
}

async function loadFeedback() {
  const qs = state.activeMissionId ? `?mission_id=${encodeURIComponent(state.activeMissionId)}` : "";
  const items = await apiFetch(`/api/v1/feedback${qs}`);
  const container = el("feedback-list");
  container.innerHTML = "";
  if (!items.length) {
    container.innerHTML = '<div class="muted small">No operator corrections submitted yet.</div>';
    return;
  }
  for (const fb of items) {
    const div = document.createElement("div");
    div.className = "list-item";
    const errText = fb.validation_errors.length
      ? `<div class="muted small">Errors: ${escapeHtml(fb.validation_errors.join("; "))}</div>`
      : "";
    const actions =
      fb.status === "validated"
        ? `<div class="review-actions">
             <button class="btn-small" data-review="approved" data-id="${fb.feedback_id}">Approve</button>
             <button class="btn-small" data-review="rejected" data-id="${fb.feedback_id}">Reject</button>
           </div>`
        : "";
    div.innerHTML =
      `<div><strong>${escapeHtml(fb.feedback_type)}</strong> <span class="badge ${fb.status}">${fb.status}</span></div>` +
      `<div class="muted small">Frame #${fb.frame_index} · ${escapeHtml(fb.proposed_class || fb.original_class || "-")}</div>` +
      errText +
      actions;
    container.appendChild(div);
  }

  container.querySelectorAll("[data-review]").forEach((btn) => {
    btn.onclick = async (e) => {
      e.stopPropagation();
      const decision = btn.getAttribute("data-review");
      const fid = btn.getAttribute("data-id");
      try {
        await apiFetch(`/api/v1/feedback/${fid}/review`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            reviewer_id: "local-reviewer",
            decision,
            privacy_verified: true,
            license_verified: true,
            notes: `Reviewed via workbench (${decision})`,
          }),
        });
        el("feedback-status").textContent = `Feedback ${fid} marked as ${decision}.`;
        await loadFeedback();
      } catch (err) {
        el("feedback-status").textContent = err.message;
      }
    };
  });
}

function bindEvents() {
  el("task-select").onchange = updateSelectedModelMeta;
  el("detector-select").onchange = updateSelectedModelMeta;

  document.querySelectorAll(".variant-tabs .tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".variant-tabs .tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      state.viewMode = tab.getAttribute("data-mode");
      renderCurrentFrame();
    };
  });

  el("frame-slider").oninput = (e) => {
    state.currentFrameIndex = Number(e.target.value);
    renderCurrentFrame();
  };
  el("prev-frame").onclick = () => {
    state.currentFrameIndex = Math.max(0, state.currentFrameIndex - 1);
    renderCurrentFrame();
  };
  el("next-frame").onclick = () => {
    const maxVal = Number(el("frame-slider").max) || 0;
    state.currentFrameIndex = Math.min(maxVal, state.currentFrameIndex + 1);
    renderCurrentFrame();
  };

  el("mission-form").onsubmit = async (e) => {
    e.preventDefault();
    const btn = el("analyze-btn");
    const status = el("mission-form-status");
    const chosenEnhancers = Array.from(
      document.querySelectorAll('input[name="enhancer_choice"]:checked')
    ).map((cb) => cb.value);

    if (!chosenEnhancers.length) {
      status.textContent = "Select at least one enhancement model.";
      return;
    }

    btn.disabled = true;
    status.textContent = `Ingesting media and launching ${chosenEnhancers.length} independent enhancer workers...`;
    try {
      const formData = new FormData(e.target);
      formData.set("enhancer_ids", chosenEnhancers.join(","));
      const detOverride = el("detector-select").value;
      formData.set("detector_model_ids", detOverride || "");
      formData.set("wait", "false");

      const launched = await apiFetch("/api/v1/pool/missions", {
        method: "POST",
        body: formData,
      });
      status.textContent =
        `Started mission '${launched.name}' (${launched.total_frames} frames, ` +
        `${launched.enhancement_runs.length} enhancement producers, ${launched.detection_runs.length} detection consumers).`;
      await loadMissions();
      await selectMission(launched.mission_id);
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  };

  el("add-enhancer-btn").onclick = async () => {
    if (!state.activeMissionId) return;
    const enhId = el("add-enhancer-select").value;
    const taskId = el("task-select").value;
    const detOverride = el("detector-select").value || null;
    try {
      await apiFetch(`/api/v1/pool/missions/${state.activeMissionId}/enhancements`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          enhancer_id: enhId,
          auto_detect_task: taskId,
          detector_model_id: detOverride,
          wait: false,
        }),
      });
      await refreshActiveMission(false);
    } catch (err) {
      el("mission-form-status").textContent = `Pool trigger error: ${err.message}`;
    }
  };

  el("qa-form").onsubmit = async (e) => {
    e.preventDefault();
    const question = el("qa-input").value.trim();
    if (!question) return;
    const respBox = el("qa-response");
    respBox.classList.remove("hidden");
    respBox.textContent = "Querying local evidence index...";
    try {
      const res = await apiFetch("/api/v1/qa/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mission_id: state.activeMissionId,
          question,
          use_local_llm: true,
        }),
      });
      respBox.textContent = `[${res.engine}] ${res.answer}`;
      const citBox = el("qa-citations");
      citBox.innerHTML = "";
      for (const c of res.citations) {
        const div = document.createElement("div");
        div.className = "list-item";
        const gps = c.geo.latitude != null ? ` · GPS ${c.geo.latitude.toFixed(4)},${c.geo.longitude.toFixed(4)}` : "";
        div.innerHTML =
          `<strong>Frame #${c.frame_index}</strong> (t=${c.timestamp_sec.toFixed(2)}s) · ` +
          `${escapeHtml(c.class_name)} #${c.track_id ?? "-"} (${(c.confidence * 100).toFixed(0)}%)${gps}`;
        div.onclick = () => jumpToFrame(c.frame_index);
        citBox.appendChild(div);
      }
    } catch (err) {
      respBox.textContent = `Error: ${err.message}`;
    }
  };

  el("feedback-form").onsubmit = async (e) => {
    e.preventDefault();
    if (!state.activeMissionId) {
      el("feedback-status").textContent = "Select a mission first.";
      return;
    }
    const f = e.target;
    const x1 = f.x1.value ? Number(f.x1.value) : null;
    const y1 = f.y1.value ? Number(f.y1.value) : null;
    const x2 = f.x2.value ? Number(f.x2.value) : null;
    const y2 = f.y2.value ? Number(f.y2.value) : null;
    const bbox = x1 != null && y1 != null && x2 != null && y2 != null ? { x1, y1, x2, y2 } : null;

    try {
      const rec = await apiFetch("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mission_id: state.activeMissionId,
          frame_index: state.currentFrameIndex,
          detection_id: f.detection_id.value.trim() || null,
          feedback_type: f.feedback_type.value,
          proposed_class: f.proposed_class.value.trim() || null,
          bbox,
          notes: f.notes.value.trim(),
        }),
      });
      el("feedback-status").textContent = `Submitted (${rec.status}).`;
      await loadFeedback();
    } catch (err) {
      el("feedback-status").textContent = `Error: ${err.message}`;
    }
  };

  el("export-dataset-btn").onclick = async () => {
    const taskId = el("task-select").value;
    try {
      const exp = await apiFetch("/api/v1/feedback/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ task: taskId }),
      });
      el("feedback-status").textContent =
        `Exported ${exp.dataset_version} (${exp.total_samples} samples: train=${exp.train_count}, val=${exp.val_count}, test=${exp.test_count}).`;
    } catch (err) {
      el("feedback-status").textContent = `Export error: ${err.message}`;
    }
  };
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
