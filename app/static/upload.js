(() => {
  const healthBanner = document.getElementById("health-banner");
  const uploadForm = document.getElementById("upload-form");
  const uploadButton = document.getElementById("upload-button");
  const uploadMessage = document.getElementById("upload-message");
  const jobsBody = document.getElementById("jobs-body");
  const refreshButton = document.getElementById("refresh-jobs");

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
      cell.colSpan = 7;
      cell.className = "muted";
      cell.textContent = "No jobs yet.";
      row.appendChild(cell);
      jobsBody.appendChild(row);
      return;
    }

    for (const job of jobs) {
      const tr = document.createElement("tr");
      tr.appendChild(createCell(String(job.id)));
      tr.appendChild(createCell(job.original_filename));
      tr.appendChild(createCell(job.sheet_type));

      const statusTd = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `badge status-${job.status}`;
      badge.textContent = job.status;
      statusTd.appendChild(badge);
      tr.appendChild(statusTd);

      tr.appendChild(createCell(formatBytes(job.file_size_bytes)));
      tr.appendChild(createCell(formatTimestamp(job.created_at)));

      const actionsTd = document.createElement("td");
      actionsTd.className = "actions";
      const reviewLink = document.createElement("a");
      reviewLink.href = `/review?job_id=${encodeURIComponent(job.id)}`;
      reviewLink.textContent = "Review";
      actionsTd.appendChild(reviewLink);

      const xlsxLink = document.createElement("a");
      xlsxLink.href = `/api/jobs/${encodeURIComponent(job.id)}/export.xlsx`;
      xlsxLink.textContent = "Excel";
      actionsTd.appendChild(xlsxLink);
      tr.appendChild(actionsTd);

      jobsBody.appendChild(tr);
    }
  }

  async function loadJobs() {
    try {
      const response = await fetch("/api/jobs?limit=50");
      const data = await response.json();
      if (!response.ok) {
        setFeedback(data.detail || "Failed to load jobs.", true);
        return;
      }
      renderJobs(data.items);
    } catch {
      setFeedback("Network error while loading jobs.", true);
    }
  }

  uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const formData = new FormData(uploadForm);
    uploadButton.disabled = true;
    setFeedback("Uploading…");

    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        setFeedback(detail || `Upload failed (${response.status}).`, true);
        return;
      }
      setFeedback(`Created job #${data.job.id}: ${data.message}`);
      uploadForm.reset();
      document.getElementById("sheet-type").value = "default";
      await loadJobs();
    } catch {
      setFeedback("Network error during upload.", true);
    } finally {
      uploadButton.disabled = false;
    }
  });

  refreshButton.addEventListener("click", loadJobs);

  loadHealth();
  loadJobs();
})();
