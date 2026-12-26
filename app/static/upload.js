(() => {
  const MAX_BYTES = 15 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".pdf"]);
  const POLL_INTERVAL_MS = 3000;

  const healthBanner = document.getElementById("health-banner");
  const uploadForm = document.getElementById("upload-form");
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const rulesInput = document.getElementById("rules-input");
  const selectedFileLabel = document.getElementById("selected-file-label");
  const progressWrap = document.getElementById("progress-wrap");
  const progressBar = document.getElementById("progress-bar");
  const progressText = document.getElementById("progress-text");
  const uploadButton = document.getElementById("upload-button");
  const uploadMessage = document.getElementById("upload-message");
  const jobsBody = document.getElementById("jobs-body");
  const refreshButton = document.getElementById("refresh-jobs");
  const lastRefresh = document.getElementById("last-refresh");

  let droppedFile = null;

  function basename(path) {
    if (!path) return "—";
    const parts = path.split(/[\\/]/);
    return parts[parts.length - 1] || path;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 1024) return `${bytes || 0} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
  }

  function setFeedback(message, isError = false) {
    uploadMessage.textContent = message;
    uploadMessage.className = isError ? "feedback error" : "feedback success";
  }

  function setProgress(percent, visible = true) {
    progressWrap.classList.toggle("hidden", !visible);
    progressWrap.setAttribute("aria-hidden", String(!visible));
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    progressBar.style.width = `${clamped}%`;
    progressText.textContent = `${clamped}%`;
  }

  function getSelectedFile() {
    return droppedFile || (fileInput.files && fileInput.files[0]) || null;
  }

  function updateFileSelection(file) {
    if (!file) {
      selectedFileLabel.textContent = "JPG, PNG, or PDF up to 15 MB";
      dropZone.classList.remove("has-file");
      return;
    }
    selectedFileLabel.textContent = `${file.name} (${formatBytes(file.size)})`;
    dropZone.classList.add("has-file");
  }

  function validateSelectedFile(file) {
    if (!file) return "Please select an inspection sheet file.";
    const dot = file.name.lastIndexOf(".");
    const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return `Unsupported file type '${ext || "unknown"}'. Use JPG, PNG, or PDF.`;
    }
    if (file.size === 0) return "Selected file is empty.";
    if (file.size > MAX_BYTES) return "File exceeds the 15 MB limit.";
    return null;
  }

  function createCell(text, className = "") {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) td.className = className;
    return td;
  }

  async function loadHealth() {
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      if (!response.ok) {
        healthBanner.textContent = `Service error: ${data.detail || response.status}`;
        healthBanner.className = "status-bar error";
        return;
      }
      const geminiState = data.gemini_configured ? "configured" : "key missing";
      const sheetsState = data.google_sheets_configured ? "configured" : "optional/unset";
      healthBanner.textContent = `API OK · v${data.version} · Model: ${data.gemini_model} (${geminiState}) · Sheets: ${sheetsState}`;
      healthBanner.className = "status-bar ok";
    } catch {
      healthBanner.textContent = "Unable to reach API health endpoint.";
      healthBanner.className = "status-bar error";
    }
  }

  function renderJobs(jobs) {
    jobsBody.textContent = "";
    if (!jobs || jobs.length === 0) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 8;
      cell.className = "muted";
      cell.textContent = "No jobs yet.";
      row.appendChild(cell);
      jobsBody.appendChild(row);
      return;
    }

    for (const job of jobs) {
      const tr = document.createElement("tr");
      const idTd = createCell(job.id.slice(0, 8), "mono");
      idTd.title = job.id;
      tr.appendChild(idTd);

      const srcTd = createCell(basename(job.source_file));
      srcTd.title = job.source_file;
      tr.appendChild(srcTd);

      tr.appendChild(createCell(job.template_name));

      const statusTd = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `badge status-${job.status}`;
      badge.textContent = job.status;
      statusTd.appendChild(badge);
      tr.appendChild(statusTd);

      tr.appendChild(createCell(String(job.page_count)));

      const detailTd = document.createElement("td");
      if (job.error) {
        const errSpan = document.createElement("span");
        errSpan.className = "error-text";
        errSpan.textContent = job.error;
        detailTd.appendChild(errSpan);
        if (job.cleaned_file) {
          const cleanedNote = document.createElement("div");
          cleanedNote.className = "muted small-note";
          cleanedNote.textContent = `Cleaned: ${basename(job.cleaned_file)}`;
          detailTd.appendChild(cleanedNote);
        }
      } else if (job.cleaned_file) {
        detailTd.textContent = basename(job.cleaned_file);
        detailTd.title = job.cleaned_file;
      } else {
        detailTd.className = "muted";
        detailTd.textContent = "—";
      }
      tr.appendChild(detailTd);

      tr.appendChild(createCell(formatTimestamp(job.created_at)));

      const actionsTd = document.createElement("td");
      actionsTd.className = "actions";
      if (job.status === "needs_review") {
        const reviewLink = document.createElement("a");
        reviewLink.href = `/review?job_id=${encodeURIComponent(job.id)}`;
        reviewLink.className = "review-cta";
        reviewLink.textContent = "Review";
        actionsTd.appendChild(reviewLink);
      } else {
        const logLink = document.createElement("a");
        logLink.href = `/review?job_id=${encodeURIComponent(job.id)}`;
        logLink.textContent = "Details";
        actionsTd.appendChild(logLink);
      }

      const xlsxLink = document.createElement("a");
      xlsxLink.href = `/api/jobs/${encodeURIComponent(job.id)}/export.xlsx`;
      xlsxLink.textContent = "Download Excel";
      actionsTd.appendChild(xlsxLink);

      const sheetsBtn = document.createElement("button");
      sheetsBtn.type = "button";
      sheetsBtn.className = "link-btn";
      sheetsBtn.textContent = "Export to Sheets";
      sheetsBtn.addEventListener("click", async () => {
        sheetsBtn.disabled = true;
        try {
          const resp = await fetch(`/api/jobs/${encodeURIComponent(job.id)}/sheets`, { method: "POST" });
          const payload = await resp.json();
          if (!resp.ok) {
            setFeedback(payload.detail || `Sheets export failed (${resp.status}).`, true);
            return;
          }
          uploadMessage.textContent = "Exported to Google Sheets: ";
          uploadMessage.className = "feedback success";
          const link = document.createElement("a");
          link.href = payload.google_sheet_url;
          link.target = "_blank";
          link.rel = "noopener";
          link.textContent = payload.google_sheet_url;
          uploadMessage.appendChild(link);
        } catch {
          setFeedback("Network error while exporting to Google Sheets.", true);
        } finally {
          sheetsBtn.disabled = false;
        }
      });
      actionsTd.appendChild(sheetsBtn);
      tr.appendChild(actionsTd);

      jobsBody.appendChild(tr);
    }
  }

  let isLoadingJobs = false;
  async function loadJobs() {
    if (isLoadingJobs) return;
    isLoadingJobs = true;
    try {
      const response = await fetch("/api/jobs?limit=50");
      const data = await response.json();
      if (!response.ok) {
        return;
      }
      renderJobs(data.items);
      lastRefresh.textContent = `updated ${new Date().toLocaleTimeString()}`;
    } catch {
      // Keep polling quietly on transient errors.
    } finally {
      isLoadingJobs = false;
    }
  }

  // Drag-and-drop interactions
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (event) => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (!files || files.length === 0) return;
    droppedFile = files[0];
    try {
      const dt = new DataTransfer();
      dt.items.add(droppedFile);
      fileInput.files = dt.files;
    } catch {
      // Fallback to droppedFile reference if DataTransfer is unavailable.
    }
    updateFileSelection(droppedFile);
    const err = validateSelectedFile(droppedFile);
    if (err) setFeedback(err, true);
    else setFeedback("");
  });

  fileInput.addEventListener("change", () => {
    droppedFile = null;
    const file = getSelectedFile();
    updateFileSelection(file);
    if (file) {
      const err = validateSelectedFile(file);
      if (err) setFeedback(err, true);
      else setFeedback("");
    }
  });

  uploadForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const file = getSelectedFile();
    const validationError = validateSelectedFile(file);
    if (validationError) {
      setFeedback(validationError, true);
      return;
    }

    const templateName = document.getElementById("template-name").value.trim() || "default";
    const formData = new FormData();
    formData.append("file", file);
    formData.append("template_name", templateName);
    if (rulesInput.files && rulesInput.files[0]) {
      formData.append("rules_file", rulesInput.files[0]);
    }

    uploadButton.disabled = true;
    setProgress(0, true);
    setFeedback("Uploading…");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");

    xhr.upload.onprogress = (progressEvent) => {
      if (progressEvent.lengthComputable && progressEvent.total > 0) {
        const pct = (progressEvent.loaded / progressEvent.total) * 100;
        setProgress(pct, true);
      }
    };

    xhr.onload = () => {
      uploadButton.disabled = false;
      let data = {};
      try {
        data = JSON.parse(xhr.responseText || "{}");
      } catch {
        data = {};
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        setProgress(100, true);
        const jobId = data.job_id || (data.job && data.job.id) || "";
        setFeedback(`Uploaded job ${jobId.slice(0, 8)} — processing started.`);
        uploadForm.reset();
        droppedFile = null;
        document.getElementById("template-name").value = "default";
        updateFileSelection(null);
        loadJobs();
        setTimeout(() => setProgress(0, false), 1200);
      } else {
        setProgress(0, false);
        const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || "");
        setFeedback(detail || `Upload failed (${xhr.status}).`, true);
      }
    };

    xhr.onerror = () => {
      uploadButton.disabled = false;
      setProgress(0, false);
      setFeedback("Network error during upload.", true);
    };

    xhr.send(formData);
  });

  refreshButton.addEventListener("click", loadJobs);

  loadHealth();
  loadJobs();
  setInterval(loadJobs, POLL_INTERVAL_MS);
})();
