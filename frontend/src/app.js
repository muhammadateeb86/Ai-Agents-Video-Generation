const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  status: null,
  busy: false,
};

function setBusy(busy) {
  state.busy = busy;
  $$("button").forEach((button) => {
    if (button.id !== "refreshBtn") button.disabled = busy;
  });
  $("#systemStatus").textContent = busy ? "Running" : "Ready";
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || response.statusText);
  }
  return response.json();
}

function setProgress(job = {}) {
  const progress = Number(job.progress || 0);
  $("#progressBar").style.width = `${progress}%`;
  $("#jobPhase").textContent = job.phase || "Idle";
  $("#jobMessage").textContent = job.message || "No active job.";

  const phase = (job.phase || "").toLowerCase();
  const map = {
    story: "#phaseStory",
    audio: "#phaseAudio",
    video: "#phaseVideo",
    edit: "#phaseEdit",
  };
  Object.values(map).forEach((selector) => $(selector).classList.remove("active"));
  if (map[phase]) $(map[phase]).classList.add("active");
}

function renderStatus(payload) {
  state.status = payload;
  const story = payload.story || {};
  const audio = payload.audio || {};
  const video = payload.video || {};
  const assets = payload.assets || {};
  const history = payload.history || [];

  const scenes = story.scenes || [];
  $("#sceneCount").textContent = scenes.length;
  $("#durationCount").textContent = `${story.summary?.estimated_duration_seconds || Math.round((audio.summary?.total_duration_ms || 0) / 1000)}s`;
  $("#renderCount").textContent = video.summary?.rendered_clips || 0;
  $("#versionCount").textContent = history.length;

  const videoEl = $("#videoPreview");
  const empty = $("#emptyVideo");
  if (assets.final_video_url) {
    const url = `${assets.final_video_url}?t=${Date.now()}`;
    videoEl.src = url;
    videoEl.style.display = "block";
    empty.style.display = "none";
    $("#downloadLink").href = assets.download_url || assets.final_video_url;
    $("#downloadLink").setAttribute("aria-disabled", "false");
  } else {
    videoEl.removeAttribute("src");
    videoEl.style.display = "none";
    empty.style.display = "grid";
    $("#downloadLink").href = "#";
    $("#downloadLink").setAttribute("aria-disabled", "true");
  }

  renderHistory(history);
}

function renderHistory(history) {
  const target = $("#historyList");
  if (!history.length) {
    target.textContent = "No snapshots yet. Apply an edit to create the first restore point.";
    return;
  }

  target.innerHTML = history
    .slice()
    .reverse()
    .map((entry) => `
      <div class="history-item">
        <span class="version-badge">v${entry.version}</span>
        <div>
          <strong>${entry.reason || "snapshot"}</strong>
          <div class="muted">${new Date(entry.created_at).toLocaleString()}</div>
        </div>
        <button data-revert="${entry.version}">Revert</button>
      </div>
    `)
    .join("");

  $$("[data-revert]").forEach((button) => {
    button.addEventListener("click", () => revertVersion(Number(button.dataset.revert)));
  });
}

async function refreshStatus() {
  const payload = await api("/api/status");
  renderStatus(payload);
}

async function runPipeline(phase) {
  const prompt = $("#promptInput").value.trim();
  if ((phase === "all" || phase === "story") && !prompt) {
    $("#jobMessage").textContent = "Prompt is required for story/full pipeline runs.";
    return;
  }

  setBusy(true);
  setProgress({ phase, progress: 2, message: "Submitting job..." });

  try {
    const { job_id } = await api("/api/pipeline", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        phase,
        include_subtitles: $("#subtitlesToggle").checked,
        enable_lipsync: $("#lipsyncToggle").checked,
      }),
    });

    await watchJob(job_id);
    await refreshStatus();
  } catch (error) {
    $("#jobMessage").textContent = error.message;
    $("#systemStatus").textContent = "Error";
  } finally {
    setBusy(false);
  }
}

function watchJob(jobId) {
  return new Promise((resolve) => {
    const events = new EventSource(`/api/events/${jobId}`);
    events.onmessage = (event) => {
      const job = JSON.parse(event.data);
      setProgress(job);
      if (job.status === "success" || job.status === "failed") {
        events.close();
        if (job.status === "failed") $("#systemStatus").textContent = "Error";
        resolve(job);
      }
    };
    events.onerror = () => {
      events.close();
      resolve();
    };
  });
}

async function applyEdit() {
  const query = $("#editInput").value.trim();
  if (!query) {
    $("#editResult").textContent = "Type an edit request first.";
    return;
  }

  setBusy(true);
  setProgress({ phase: "edit", progress: 35, message: "Classifying and applying edit..." });
  try {
    const payload = await api("/api/edit", {
      method: "POST",
      body: JSON.stringify({ query }),
    });
    const edit = payload.edit || {};
    $("#editResult").textContent = JSON.stringify(
      {
        status: edit.status,
        intent: edit.intent?.intent,
        target: edit.intent?.target,
        scope: edit.intent?.scope,
        message: edit.message,
      },
      null,
      2,
    );
    setProgress({ phase: "edit", progress: 100, message: edit.message || "Edit complete" });
    renderStatus(payload.status);
  } catch (error) {
    $("#editResult").textContent = error.message;
    $("#systemStatus").textContent = "Error";
  } finally {
    setBusy(false);
  }
}

async function revertVersion(version) {
  setBusy(true);
  try {
    const payload = await api("/api/revert", {
      method: "POST",
      body: JSON.stringify({ version }),
    });
    $("#editResult").textContent = payload.revert.message;
    renderStatus(payload.status);
  } catch (error) {
    $("#editResult").textContent = error.message;
  } finally {
    setBusy(false);
  }
}

function bindEvents() {
  $$("[data-phase]").forEach((button) => {
    button.addEventListener("click", () => runPipeline(button.dataset.phase));
  });
  $("#applyEditBtn").addEventListener("click", applyEdit);
  $("#historyBtn").addEventListener("click", refreshStatus);
  $("#refreshBtn").addEventListener("click", refreshStatus);
}

bindEvents();
refreshStatus().catch((error) => {
  $("#jobMessage").textContent = error.message;
  $("#systemStatus").textContent = "Offline";
});
