(() => {
  const lookupForm = document.getElementById("job-lookup-form");
  const jobIdInput = document.getElementById("job-id-input");
  const flaggedOnlyInput = document.getElementById("flagged-only");
  const feedback = document.getElementById("review-feedback");
  const summaryCard = document.getElementById("job-summary-card");
  const historyCard = document.getElementById("review-history-card");
  const jobTitle = document.getElementById("job-title");
  const jobMeta = document.getElementById("job-meta");
  const fieldsBody = document.getElementById("fields-body");
  const historyList = document.getElementById("history-list");
  const submitForm = document.getElementById("review-submit-form");

  let activeJobId = null;
  let activeCells = [];

  function setFeedback(message, isError = false) {
    feedback.textContent = message;
    feedback.className = isError ? "feedback error" : "feedback success";
  }

  function td(text, className = "") {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (className) cell.className = className;
    return cell;
  }

  function renderReview(data) {
    activeJobId = data.job.id;
    activeCells = data.cells || [];

    summaryCard.classList.remove("hidden");
    historyCard.classList.remove("hidden");

    jobTitle.textContent = `Job ${data.job.id.slice(0, 8)} — ${data.job.template_name}`;
    jobMeta.textContent = `Status: ${data.job.status} · Pages: ${data.job.page_count} · Flagged cells: ${data.flagged_count}`;

    fieldsBody.textContent = "";
    if (activeCells.length === 0) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 8;
      cell.className = "muted";
      cell.textContent = "No extracted cells recorded for this job yet.";
      row.appendChild(cell);
      fieldsBody.appendChild(row);
    } else {
      for (const cell of activeCells) {
        const tr = document.createElement("tr");
        tr.appendChild(td(String(cell.page)));
        tr.appendChild(td(`R${cell.row_index} C${cell.col_index}`));
        tr.appendChild(td(cell.value ?? "—"));
        tr.appendChild(td(cell.raw_text ?? "—"));
        tr.appendChild(td(cell.second_pass_value ?? "—"));
        tr.appendChild(td(cell.confidence != null ? `${(cell.confidence * 100).toFixed(0)}%` : "—"));

        const statusCell = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = `badge status-${cell.status}`;
        badge.textContent = cell.status;
        statusCell.appendChild(badge);
        tr.appendChild(statusCell);

        const editCell = document.createElement("td");
        const input = document.createElement("input");
        input.type = "text";
        input.dataset.cellId = cell.id;
        input.value = cell.confirmed_value ?? cell.value ?? "";
        input.dataset.initialValue = input.value;
        editCell.appendChild(input);
        tr.appendChild(editCell);

        fieldsBody.appendChild(tr);
      }
    }

    historyList.textContent = "";
    if (!data.audit_logs || data.audit_logs.length === 0) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "No audit log entries recorded yet.";
      historyList.appendChild(li);
    } else {
      for (const entry of data.audit_logs) {
        const li = document.createElement("li");
        const when = new Date(entry.created_at).toLocaleString();
        const target = entry.cell_id ? `cell ${entry.cell_id.slice(0, 8)}` : "job";
        li.textContent = `[${when}] ${entry.action} (${target}) · ${entry.detail}`;
        historyList.appendChild(li);
      }
    }
  }

  async function loadJobReview(jobId) {
    const flagged = flaggedOnlyInput.checked ? "true" : "false";
    setFeedback(`Loading job ${jobId}…`);
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/review?flagged_only=${flagged}`);
      const data = await response.json();
      if (!response.ok) {
        summaryCard.classList.add("hidden");
        historyCard.classList.add("hidden");
        setFeedback(data.detail || `Failed to load job ${jobId}.`, true);
        return;
      }
      renderReview(data);
      setFeedback(`Loaded job ${jobId}.`);
    } catch {
      setFeedback("Network error while loading review data.", true);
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

  submitForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!activeJobId) return;

    const updates = [];
    for (const input of fieldsBody.querySelectorAll("input[data-cell-id]")) {
      if (input.value !== input.dataset.initialValue) {
        updates.push({
          cell_id: input.dataset.cellId,
          confirmed_value: input.value,
        });
      }
    }

    const payload = {
      reviewer: document.getElementById("reviewer-name").value.trim() || "operator",
      mark_completed: document.getElementById("mark-completed").checked,
      updates,
    };

    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        setFeedback(detail || "Failed to save review.", true);
        return;
      }
      renderReview(data);
      setFeedback(`Saved review for job ${activeJobId}.`);
    } catch {
      setFeedback("Network error while saving review.", true);
    }
  });

  const initialId = new URLSearchParams(window.location.search).get("job_id");
  if (initialId) {
    jobIdInput.value = initialId;
    loadJobReview(initialId);
  }
})();
