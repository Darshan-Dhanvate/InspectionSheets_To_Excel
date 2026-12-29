(() => {
  const lookupForm = document.getElementById("job-lookup-form");
  const jobIdInput = document.getElementById("job-id-input");
  const reviewerInput = document.getElementById("reviewer-name");
  const feedback = document.getElementById("review-feedback");

  const workspace = document.getElementById("review-workspace");
  const jobTitle = document.getElementById("job-title");
  const jobMeta = document.getElementById("job-meta");
  const progressCounter = document.getElementById("progress-counter");
  const progressBar = document.getElementById("review-progress-bar");
  const headerXlsxLink = document.getElementById("header-xlsx-link");
  const exportSheetsBtn = document.getElementById("export-sheets-btn");
  const bannerSheetsBtn = document.getElementById("banner-sheets-btn");
  const sheetsResult = document.getElementById("sheets-result");
  const confirmAllBtn = document.getElementById("confirm-all-btn");

  const cellCard = document.getElementById("cell-card");
  const cellCrop = document.getElementById("cell-crop");
  const cropFallback = document.getElementById("crop-fallback");
  const cropCaption = document.getElementById("crop-caption");
  const cellLocation = document.getElementById("cell-location");
  const cellLimitBadge = document.getElementById("cell-limit-badge");
  const cellStatusBadge = document.getElementById("cell-status-badge");
  const conflictBanner = document.getElementById("conflict-banner");
  const firstReadCard = document.getElementById("first-read-card");
  const secondReadCard = document.getElementById("second-read-card");
  const aiValue = document.getElementById("ai-value");
  const secondPassValue = document.getElementById("second-pass-value");
  const useFirstBtn = document.getElementById("use-first-btn");
  const useSecondBtn = document.getElementById("use-second-btn");
  const cellConfidence = document.getElementById("cell-confidence");
  const cellRawText = document.getElementById("cell-raw-text");

  const confirmForm = document.getElementById("confirm-cell-form");
  const confirmedInput = document.getElementById("confirmed-input");
  const confirmBtn = document.getElementById("confirm-btn");
  const prevBtn = document.getElementById("prev-btn");
  const nextBtn = document.getElementById("next-btn");

  const completedBanner = document.getElementById("completed-banner");
  const completedTitle = document.getElementById("completed-title");
  const completedMessage = document.getElementById("completed-message");
  const downloadXlsxLink = document.getElementById("download-xlsx-link");

  const historyCard = document.getElementById("review-history-card");
  const historyList = document.getElementById("history-list");

  const savedReviewer = localStorage.getItem("inspection_reviewer");
  if (savedReviewer) reviewerInput.value = savedReviewer;
  reviewerInput.addEventListener("change", () => {
    localStorage.setItem("inspection_reviewer", reviewerInput.value.trim() || "operator");
  });

  let activeJobId = null;
  let flaggedCells = [];
  let currentIndex = 0;
  let totalFlagged = 0;
  let reviewedCount = 0;

  function setFeedback(message, isError = false) {
    feedback.textContent = message;
    if (!message) {
      feedback.className = "feedback";
      return;
    }
    feedback.className = isError ? "feedback error" : "feedback success";
  }

  function renderAuditLogs(logs) {
    historyList.textContent = "";
    if (!logs || logs.length === 0) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "No audit log entries yet.";
      historyList.appendChild(li);
      return;
    }
    for (const entry of logs) {
      const li = document.createElement("li");
      const when = new Date(entry.created_at).toLocaleString();
      const target = entry.cell_id ? `cell ${entry.cell_id.slice(0, 8)}` : "job";
      li.textContent = `[${when}] ${entry.action} (${target}) · ${entry.detail}`;
      historyList.appendChild(li);
    }
  }

  function updateProgress() {
    if (totalFlagged === 0) {
      progressCounter.textContent = "0 flagged";
      progressBar.style.width = "100%";
      return;
    }
    if (flaggedCells.length === 0) {
      progressCounter.textContent = `${totalFlagged} of ${totalFlagged} flagged reviewed`;
      progressBar.style.width = "100%";
      return;
    }
    const position = Math.min(totalFlagged, reviewedCount + currentIndex + 1);
    progressCounter.textContent = `${position} of ${totalFlagged} flagged`;
    const pct = Math.round((reviewedCount / totalFlagged) * 100);
    progressBar.style.width = `${pct}%`;
  }

  function renderCurrentCell() {
    updateProgress();

    if (flaggedCells.length === 0) {
      cellCard.classList.add("hidden");
      confirmAllBtn.disabled = true;
      completedBanner.classList.remove("hidden");
      downloadXlsxLink.href = `/api/jobs/${encodeURIComponent(activeJobId)}/export.xlsx`;
      return;
    }

    completedBanner.classList.add("hidden");
    cellCard.classList.remove("hidden");
    confirmAllBtn.disabled = false;

    if (currentIndex < 0) currentIndex = 0;
    if (currentIndex >= flaggedCells.length) currentIndex = flaggedCells.length - 1;

    const cell = flaggedCells[currentIndex];
    if (cell.row_index < 0) {
      cellLocation.textContent = `Page ${cell.page} · ${cell.column_name || "Header Field"}`;
    } else {
      const colLabel = cell.column_name
        ? `${cell.column_name} (Col ${cell.col_index})`
        : `Col ${cell.col_index}`;
      cellLocation.textContent = `Page ${cell.page} · Row ${cell.row_index} · ${colLabel}`;
    }
    cellStatusBadge.textContent = cell.status;
    cellStatusBadge.className = `badge status-${cell.status}`;

    if (cell.limit_text) {
      cellLimitBadge.textContent = `Limits: ${cell.limit_text}`;
      cellLimitBadge.classList.remove("hidden");
    } else {
      cellLimitBadge.classList.add("hidden");
    }

    aiValue.textContent = cell.value ?? "—";
    secondPassValue.textContent = cell.second_pass_value ?? "—";
    useFirstBtn.disabled = cell.value == null;
    useSecondBtn.disabled = cell.second_pass_value == null;

    const hasConflict = Boolean(cell.reads_differ);
    conflictBanner.classList.toggle("hidden", !hasConflict);
    firstReadCard.classList.toggle("conflict", hasConflict);
    secondReadCard.classList.toggle("conflict", hasConflict);
    confirmedInput.classList.toggle("input-conflict", hasConflict);

    cellConfidence.textContent = cell.confidence != null ? `${(cell.confidence * 100).toFixed(1)}%` : "—";
    cellRawText.textContent = cell.raw_text || "—";

    cropCaption.textContent = cell.merged_span
      ? "Source cell image (merged span)"
      : "Source cell image";

    if (cell.crop_url) {
      cellCrop.src = `${cell.crop_url}?v=${encodeURIComponent(cell.id)}`;
      cellCrop.classList.remove("hidden");
      cropFallback.classList.add("hidden");
    } else {
      cellCrop.removeAttribute("src");
      cellCrop.classList.add("hidden");
      cropFallback.classList.remove("hidden");
    }

    // Do not silently substitute a disagreeing second-pass value over the first read.
    confirmedInput.value = hasConflict
      ? (cell.value ?? "")
      : (cell.second_pass_value ?? cell.value ?? "");
    prevBtn.disabled = currentIndex === 0;
    nextBtn.disabled = currentIndex >= flaggedCells.length - 1;
    confirmedInput.focus();
    confirmedInput.select();
  }

  useFirstBtn.addEventListener("click", () => {
    const cell = flaggedCells[currentIndex];
    if (!cell) return;
    confirmedInput.value = cell.value ?? "";
    confirmedInput.focus();
  });

  useSecondBtn.addEventListener("click", () => {
    const cell = flaggedCells[currentIndex];
    if (!cell) return;
    confirmedInput.value = cell.second_pass_value ?? "";
    confirmedInput.focus();
  });

  cellCrop.addEventListener("error", () => {
    cellCrop.classList.add("hidden");
    cropFallback.classList.remove("hidden");
  });

  function applyReviewPayload(data) {
    activeJobId = data.job.id;
    flaggedCells = data.cells || [];
    reviewedCount = data.reviewed_count ?? 0;
    totalFlagged = data.total_flagged ?? flaggedCells.length;

    workspace.classList.remove("hidden");
    historyCard.classList.remove("hidden");

    jobTitle.textContent = `Job ${data.job.id.slice(0, 8)} — ${data.job.template_name}`;
    jobMeta.textContent = `Status: ${data.job.status} · Pages: ${data.job.page_count} · Remaining flagged: ${data.flagged_count}`;
    const xlsxUrl = `/api/jobs/${encodeURIComponent(activeJobId)}/export.xlsx`;
    headerXlsxLink.href = xlsxUrl;
    downloadXlsxLink.href = xlsxUrl;
    sheetsResult.textContent = "";
    sheetsResult.className = "feedback";
    if (totalFlagged === 0) {
      completedTitle.textContent = "No flagged cells to review";
      completedMessage.textContent =
        data.job.status === "completed"
          ? "All cells passed validation — review not needed. Job status is completed."
          : `No flagged cells found. Current status: ${data.job.status}.`;
    } else {
      completedTitle.textContent = "All flagged cells reviewed";
      completedMessage.textContent =
        data.job.status === "completed"
          ? "All flagged cells have been reviewed and job status is completed."
          : `Current status: ${data.job.status}.`;
    }

    renderAuditLogs(data.audit_logs);
    renderCurrentCell();
  }

  async function loadJobReview(jobId) {
    setFeedback(`Loading job ${jobId}…`);
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/review?flagged_only=true`);
      const data = await response.json();
      if (!response.ok) {
        workspace.classList.add("hidden");
        historyCard.classList.add("hidden");
        setFeedback(data.detail || `Failed to load job ${jobId}.`, true);
        return;
      }
      currentIndex = 0;
      applyReviewPayload(data);
      setFeedback(`Loaded job ${jobId.slice(0, 8)}.`);
    } catch {
      setFeedback("Network error while loading review data.", true);
    }
  }

  async function confirmCurrentCell() {
    if (!activeJobId || flaggedCells.length === 0) return;
    const cell = flaggedCells[currentIndex];
    const reviewer = reviewerInput.value.trim() || "operator";
    const confirmedValue = confirmedInput.value;

    confirmBtn.disabled = true;
    try {
      const response = await fetch(`/api/reviews/${encodeURIComponent(cell.id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          confirmed_value: confirmedValue === "" ? null : confirmedValue,
          reviewer,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        setFeedback(detail || "Failed to confirm cell.", true);
        return;
      }

      flaggedCells.splice(currentIndex, 1);
      reviewedCount += 1;
      if (currentIndex >= flaggedCells.length) {
        currentIndex = Math.max(0, flaggedCells.length - 1);
      }
      jobMeta.textContent = `Status: ${data.job.status} · Pages: ${data.job.page_count} · Remaining flagged: ${data.remaining_flagged}`;
      if (data.remaining_flagged === 0) {
        setFeedback(`Job ${activeJobId.slice(0, 8)} completed!`);
        await loadJobReview(activeJobId);
      } else {
        setFeedback(`Confirmed cell at R${cell.row_index} C${cell.col_index}. ${data.remaining_flagged} remaining.`);
        renderCurrentCell();
      }
    } catch {
      setFeedback("Network error while confirming cell.", true);
    } finally {
      confirmBtn.disabled = false;
    }
  }

  lookupForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const id = jobIdInput.value.trim();
    if (!id) return;
    const url = new URL(window.location.href);
    url.searchParams.set("job_id", id);
    window.history.replaceState({}, "", url.toString());
    loadJobReview(id);
  });

  confirmForm.addEventListener("submit", (event) => {
    event.preventDefault();
    confirmCurrentCell();
  });

  prevBtn.addEventListener("click", () => {
    if (currentIndex > 0) {
      currentIndex -= 1;
      renderCurrentCell();
    }
  });

  nextBtn.addEventListener("click", () => {
    if (currentIndex < flaggedCells.length - 1) {
      currentIndex += 1;
      renderCurrentCell();
    }
  });

  confirmAllBtn.addEventListener("click", async () => {
    if (!activeJobId || flaggedCells.length === 0) return;
    const reviewer = reviewerInput.value.trim() || "operator";
    confirmAllBtn.disabled = true;
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/confirm-all`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviewer }),
      });
      const data = await response.json();
      if (!response.ok) {
        setFeedback(data.detail || "Failed to confirm all cells.", true);
        return;
      }
      applyReviewPayload(data);
      setFeedback(`All flagged cells confirmed. Job status: ${data.job.status}.`);
    } catch {
      setFeedback("Network error during confirm all.", true);
    } finally {
      confirmAllBtn.disabled = flaggedCells.length === 0;
    }
  });

  async function exportToSheets() {
    if (!activeJobId) return;
    exportSheetsBtn.disabled = true;
    bannerSheetsBtn.disabled = true;
    sheetsResult.textContent = "Exporting to Google Sheets…";
    sheetsResult.className = "feedback";
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/sheets`, { method: "POST" });
      const data = await response.json();
      if (!response.ok) {
        sheetsResult.textContent = data.detail || `Sheets export failed (${response.status}).`;
        sheetsResult.className = "feedback error";
        return;
      }
      sheetsResult.textContent = "Google Sheet created: ";
      sheetsResult.className = "feedback success";
      const link = document.createElement("a");
      link.href = data.google_sheet_url;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = data.google_sheet_url;
      sheetsResult.appendChild(link);
    } catch {
      sheetsResult.textContent = "Network error while exporting to Google Sheets.";
      sheetsResult.className = "feedback error";
    } finally {
      exportSheetsBtn.disabled = false;
      bannerSheetsBtn.disabled = false;
    }
  }

  exportSheetsBtn.addEventListener("click", exportToSheets);
  bannerSheetsBtn.addEventListener("click", exportToSheets);

  const initialId = new URLSearchParams(window.location.search).get("job_id");
  if (initialId) {
    jobIdInput.value = initialId;
    loadJobReview(initialId);
  }
})();
