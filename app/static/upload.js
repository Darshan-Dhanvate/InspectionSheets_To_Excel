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
    if (Number.isNaN(date.getTime())) return iso;
    return date.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  }

  function setFeedback(message, isError = false) {
    uploadMessage.textContent = message;
    if (!message) {
      uploadMessage.className = "feedback";
      return;
    }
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

  function createTruncatedCell(text, title, className = "") {
    const td = document.createElement("td");
    if (className) td.className = className;
    const span = document.createElement("span");
    span.className = "truncate";
    span.textContent = text;
    if (title) span.title = title;
    td.appendChild(span);
    return td;
  }

  function createSeparator() {
    const sep = document.createElement("span");
    sep.className = "action-sep";
    sep.setAttribute("aria-hidden", "true");
    sep.textContent = "|";
    return sep;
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
      cell.className = "muted empty-row";
      cell.textContent = "No jobs yet.";
      row.appendChild(cell);
      jobsBody.appendChild(row);
      return;
    }

    for (const job of jobs) {
      const tr = document.createElement("tr");

      const idTd = createTruncatedCell(job.id.slice(0, 8), job.id, "col-id mono");
      tr.appendChild(idTd);

      const srcName = basename(job.source_file);
      tr.appendChild(createTruncatedCell(srcName, job.source_file || srcName, "col-source"));

      tr.appendChild(createTruncatedCell(job.template_name, job.template_name, "col-template"));

      const statusTd = document.createElement("td");
      statusTd.className = "col-status";
      const badge = document.createElement("span");
      badge.className = `badge status-${job.status}`;
      badge.textContent = job.status;
      badge.title = job.status;
      statusTd.appendChild(badge);
      tr.appendChild(statusTd);

      const pagesTd = document.createElement("td");
      pagesTd.className = "col-pages";
      pagesTd.textContent = String(job.page_count);
      tr.appendChild(pagesTd);

      const detailTd = document.createElement("td");
      detailTd.className = "col-cleaned";
      if (job.error) {
        const errSpan = document.createElement("span");
        errSpan.className = "error-text truncate";
        errSpan.textContent = job.error;
        errSpan.title = job.error;
        detailTd.appendChild(errSpan);
      } else if (job.cleaned_file) {
        const cleanedSpan = document.createElement("span");
        cleanedSpan.className = "truncate";
        cleanedSpan.textContent = basename(job.cleaned_file);
        cleanedSpan.title = job.cleaned_file;
        detailTd.appendChild(cleanedSpan);
      } else {
        detailTd.classList.add("muted");
        detailTd.textContent = "—";
      }
      tr.appendChild(detailTd);

      const createdTd = document.createElement("td");
      createdTd.className = "col-created";
      createdTd.textContent = formatTimestamp(job.created_at);
      if (job.created_at) {
        const d = new Date(job.created_at);
        createdTd.title = Number.isNaN(d.getTime()) ? job.created_at : d.toLocaleString();
      }
      tr.appendChild(createdTd);

      const actionsTd = document.createElement("td");
      actionsTd.className = "col-actions";
      const actions = document.createElement("div");
      actions.className = "actions";

      const reviewLink = document.createElement("a");
      reviewLink.href = `/review?job_id=${encodeURIComponent(job.id)}`;
      if (job.status === "needs_review") {
        reviewLink.className = "review-cta";
        reviewLink.textContent = "Review";
      } else {
        reviewLink.textContent = "Details";
      }
      actions.appendChild(reviewLink);
      actions.appendChild(createSeparator());

      const xlsxLink = document.createElement("a");
      xlsxLink.href = `/api/jobs/${encodeURIComponent(job.id)}/export.xlsx`;
      xlsxLink.textContent = "Excel";
      xlsxLink.title = "Download Excel workbook";
      actions.appendChild(xlsxLink);
      actions.appendChild(createSeparator());

      const sheetsBtn = document.createElement("button");
      sheetsBtn.type = "button";
      sheetsBtn.className = "link-btn";
      sheetsBtn.textContent = "Sheets";
      sheetsBtn.title = "Export to Google Sheets";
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
      actions.appendChild(sheetsBtn);
      actionsTd.appendChild(actions);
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
      if (!response.ok) return;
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
