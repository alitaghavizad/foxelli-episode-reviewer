"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const KEY_STORE = "episode-reviewer-key";   // sessionStorage only: gone when the tab closes
  const CATEGORY_LABEL = {
    character_consistency: "Character", continuity: "Continuity", visual_defect: "Visual defect",
    audio: "Audio", story: "Story", clarity: "Clarity", pacing: "Pacing", shot_choice: "Shots",
    performance: "Performance", edit_suggestion: "Edit",
  };
  const STAGES = [
    ["ingest", "Reading the video"], ["shots", "Finding shots"], ["bible", "Identifying characters"],
    ["detectors", "Checking visuals and audio"], ["strategist", "Reviewing like a strategist"], ["verify", "Verifying findings"],
  ];

  let limits = { vision: "gemini", max_duration_s: 150, max_upload_mb: 200 };
  let duration = 0;
  let issues = [];
  let activeFilter = "all";
  let jobId = null;

  const keyInput = $("key"), fileInput = $("file"), runBtn = $("run");

  // ---------------------------------------------------------------- setup
  keyInput.value = sessionStorage.getItem(KEY_STORE) || "";
  keyInput.addEventListener("input", () => { sessionStorage.setItem(KEY_STORE, keyInput.value.trim()); updateRun(); });
  $("key-toggle").addEventListener("click", (e) => {
    const show = keyInput.type === "password";
    keyInput.type = show ? "text" : "password";
    e.target.textContent = show ? "Hide" : "Show";
    e.target.setAttribute("aria-pressed", String(show));
  });
  $("key-forget").addEventListener("click", () => { keyInput.value = ""; sessionStorage.removeItem(KEY_STORE); updateRun(); });

  fetch("/api/limits").then((r) => r.json()).then((l) => {
    limits = l;
    if (l.vision === "mock") { $("demo-banner").hidden = false; $("key-field").hidden = true; }
    $("limits").textContent = `One vertical episode, up to ${Math.round(l.max_duration_s / 60 * 10) / 10} minutes and ${l.max_upload_mb} MB.`;
    updateRun();
  }).catch(() => {});

  function showError(id, msg) { const el = $(id); el.textContent = msg || ""; el.hidden = !msg; }
  function keyOk() { return limits.vision === "mock" || keyInput.value.trim().length >= 20; }
  function updateRun() { runBtn.disabled = !(fileInput.files[0] && duration > 0 && keyOk() && !fileInput.dataset.invalid); }

  fileInput.addEventListener("change", async () => {
    const f = fileInput.files[0];
    duration = 0; fileInput.dataset.invalid = ""; showError("file-error", ""); $("estimate").hidden = true;
    if (!f) return updateRun();
    if (f.size > limits.max_upload_mb * 1024 * 1024) {
      fileInput.dataset.invalid = "1"; showError("file-error", `That file is ${(f.size / 1048576).toFixed(0)} MB. The limit is ${limits.max_upload_mb} MB.`);
      return updateRun();
    }
    try { duration = await readDuration(f); } catch { duration = 0; }
    if (!duration) { fileInput.dataset.invalid = "1"; showError("file-error", "This browser could not read the video. Try an MP4 (H.264)."); return updateRun(); }
    if (duration > limits.max_duration_s) {
      fileInput.dataset.invalid = "1"; showError("file-error", `That video is ${Math.round(duration)} s. The limit is ${limits.max_duration_s} s.`);
      return updateRun();
    }
    try {
      const est = await (await fetch("/api/estimate", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ duration_s: duration }) })).json();
      const over = est.cost_usd > est.cost_cap_usd;
      $("estimate").innerHTML = `Estimated cost <strong>$${est.cost_usd.toFixed(3)}</strong> (cap $${est.cost_cap_usd.toFixed(2)}), about <strong>${Math.round(est.seconds_estimate)} s</strong>. ` +
        `${est.calls_estimate} model calls. Actual usage is shown after the review.` + (over ? ` <span class="warn">The estimate is above the cap, so some findings may be skipped.</span>` : "");
      $("estimate").hidden = false;
    } catch { /* estimate is optional */ }
    updateRun();
  });

  function readDuration(file) {
    return new Promise((resolve, reject) => {
      const v = document.createElement("video");
      const url = URL.createObjectURL(file);
      v.preload = "metadata";
      v.onloadedmetadata = () => { URL.revokeObjectURL(url); resolve(v.duration); };
      v.onerror = () => { URL.revokeObjectURL(url); reject(new Error("unreadable")); };
      v.src = url;
    });
  }

  // ---------------------------------------------------------------- run
  runBtn.addEventListener("click", async () => {
    showError("run-error", "");
    runBtn.disabled = true;
    const body = new FormData();
    body.append("file", fileInput.files[0]);
    const seriesFile = $("series").files[0];
    if (seriesFile) body.append("series", seriesFile);
    [...$("cast").files].slice(0, 6).forEach((f) => body.append("cast", f));
    const headers = limits.vision === "mock" ? {} : { "X-Api-Key": keyInput.value.trim() };
    startProgress("Uploading the video");
    let res;
    try { res = await fetch("/api/reviews", { method: "POST", body, headers }); }
    catch { return failRun("Could not reach the server. Check your connection and try again."); }
    if (!res.ok) {
      let msg = "The review could not start.";
      try { msg = (await res.json()).detail || msg; } catch { /* keep default */ }
      return failRun(msg);
    }
    jobId = (await res.json()).job_id;
    listen(jobId);
  });

  function failRun(msg) {
    $("progress").hidden = true; $("setup").hidden = false; showError("run-error", msg); updateRun();
  }

  function startProgress(msg) {
    $("setup").hidden = true; $("results").hidden = true; $("progress").hidden = false;
    $("stages").innerHTML = STAGES.map(([k, label]) => `<li data-stage="${k}">${label}</li>`).join("");
    setBar(0.02, msg);
  }
  function setBar(p, msg) {
    $("bar-fill").style.width = `${Math.round(p * 100)}%`;
    document.querySelector(".bar").setAttribute("aria-valuenow", String(Math.round(p * 100)));
    if (msg) $("progress-msg").textContent = msg;
  }

  function listen(id) {
    const es = new EventSource(`/api/reviews/${id}/events`);
    let current = "";
    es.onmessage = (e) => {
      const ev = JSON.parse(e.data);
      if (ev.stage === "queued") return setBar(0.03, "Waiting to start");
      setBar(ev.pct, ev.message);
      if (ev.stage !== current && STAGES.some(([k]) => k === ev.stage)) {
        current = ev.stage;
        let seen = false;
        document.querySelectorAll("#stages li").forEach((li) => {
          if (li.dataset.stage === current) { li.className = "active"; seen = true; }
          else li.className = seen ? "" : "done";
        });
      }
    };
    es.addEventListener("end", async () => {
      es.close();
      const r = await (await fetch(`/api/reviews/${id}`)).json();
      if (r.status === "error") return failRun(`The review failed: ${r.error || "unknown error"}`);
      showResults(r, id);
    });
    es.onerror = () => { /* the browser retries; the end event closes the stream */ };
  }

  // ---------------------------------------------------------------- results
  const fmt = (s) => { const r = Math.round(s); return `${Math.floor(r / 60)}:${String(r % 60).padStart(2, "0")}`; };

  function showResults(r, id) {
    $("progress").hidden = true; $("results").hidden = false;
    issues = r.issues;
    const player = $("player");
    player.src = `/api/reviews/${id}/video`;
    renderFilters();
    renderList();
    const crit = issues.filter((i) => i.severity === "critical").length;
    $("summary").textContent = `${issues.length} issue${issues.length === 1 ? "" : "s"}, ${crit} critical.` +
      (r.usage.degraded ? ` Partial result: ${r.usage.degraded_reason}.` : "");
    renderUsage(r.usage);
  }

  function renderFilters() {
    const cats = ["all", ...new Set(issues.map((i) => i.category))];
    $("filters").innerHTML = cats.map((c) =>
      `<button type="button" class="secondary" data-cat="${c}" aria-pressed="${c === activeFilter}">${c === "all" ? "All" : CATEGORY_LABEL[c] || c}</button>`).join("");
    $("filters").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      activeFilter = b.dataset.cat; renderFilters(); renderList();
    }));
  }

  function renderList() {
    const shown = issues.filter((i) => activeFilter === "all" || i.category === activeFilter);
    $("empty").hidden = shown.length > 0;
    const list = $("issue-list");
    list.innerHTML = "";
    shown.forEach((i) => {
      const li = document.createElement("li");
      li.dataset.t = i.timecode;
      const b = document.createElement("button");
      b.type = "button";
      const tc = document.createElement("span"); tc.className = "tc"; tc.textContent = fmt(i.timecode);
      const d = document.createElement("p"); d.className = "desc"; d.textContent = i.description;   // textContent: no HTML injection
      const m = document.createElement("span"); m.className = "meta";
      const cat = document.createElement("span"); cat.textContent = CATEGORY_LABEL[i.category] || i.category;
      const sev = document.createElement("span"); sev.className = `sev-${i.severity}`; sev.textContent = i.severity === "critical" ? "Critical" : "Minor";
      m.append(cat, sev);
      b.append(tc, d, m);
      b.addEventListener("click", () => seek(i.timecode));
      li.append(b);
      list.append(li);
    });
  }

  function seek(t) {
    const p = $("player");
    p.currentTime = Math.max(0, t - 0.2);
    p.play().catch(() => {});
    p.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }

  $("player").addEventListener("timeupdate", () => {
    const t = $("player").currentTime;
    $("now").textContent = `Playing at ${fmt(t)}`;
    let active = null;
    document.querySelectorAll("#issue-list li").forEach((li) => {
      const d = t - Number(li.dataset.t);
      li.classList.remove("active");
      if (d >= -0.3 && d < 3 && !active) { active = li; }
    });
    if (active) active.classList.add("active");
  });

  function renderUsage(u) {
    const rows = Object.entries(u.per_stage).map(([k, s]) =>
      `<tr><td>${k}</td><td>${s.seconds.toFixed(1)} s</td><td>${s.peak_rss_mb.toFixed(0)} MB</td></tr>`).join("");
    $("usage").innerHTML = `<p class="help">Model cost <strong>$${u.cost_usd.toFixed(4)}</strong> over ${u.calls} calls ` +
      `(${u.tokens_in.toLocaleString()} tokens in, ${u.tokens_out.toLocaleString()} out). Total time ${u.seconds.toFixed(1)} s.</p>` +
      `<table><thead><tr><th>Stage</th><th>Time</th><th>Peak memory</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  $("again").addEventListener("click", () => {
    if (jobId) fetch(`/api/reviews/${jobId}`, { method: "DELETE" }).catch(() => {});
    jobId = null; issues = []; activeFilter = "all"; fileInput.value = ""; duration = 0;
    $("player").removeAttribute("src"); $("estimate").hidden = true;
    $("results").hidden = true; $("setup").hidden = false; updateRun();
  });
})();
