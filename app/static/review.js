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
  let activeFields = [];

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
    activeFields = data.fields || [];

    summaryCard.classList.remove("hidden");
    historyCard.classList.remove("hidden");

    jobTitle.textContent = `Job #${data.job.id} — ${data.job.original_filename}`;
    jobMeta.textContent = `Status: ${data.job.status} · Sheet type: ${data.job.sheet_type} · Flagged fields: ${data.flagged_count}`;

    fieldsBody.textContent = "";
    if (activeFields.length === 0) {
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 7;
      cell.className = "muted";
      cell.textContent = "No extracted fields recorded for this job yet.";
      row.appendChild(cell);
      fieldsBody.appendChild(row);
    } else {
      for (const field of activeFields) {
        const tr = document.createElement("tr");
        tr.appendChild(td(String(field.row_index)));
        tr.appendChild(td(field.field_name));
        tr.appendChild(td(field.raw_value ?? "—"));
        tr.appendChild(td(field.second_pass_value ?? "—"));
        tr.appendChild(td(field.confidence != null ? `${(field.confidence * 100).toFixed(0)}%` : "—"));

        const statusCell = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = `badge status-${field.status}`;
        badge.textContent = field.status;
        statusCell.appendChild(badge);
        tr.appendChild(statusCell);

        const editCell = document.createElement("td");
        const input = document.createElement("input");
        input.type = "text";
        input.dataset.fieldId = String(field.id);
        input.value = field.normalized_value ?? field.raw_value ?? "";
        input.dataset.initialValue = input.value;
        editCell.appendChild(input);
        tr.appendChild(editCell);

        fieldsBody.appendChild(tr);
      }
    }

    historyList.textContent = "";
    if (!data.reviews || data.reviews.length === 0) {
      const li = document.createElement("li");
      li.className = "muted";
      li.textContent = "No review actions recorded yet.";
      historyList.appendChild(li);
    } else {
      for (const entry of data.reviews) {
        const li = document.createElement("li");
        const when = new Date(entry.created_at).toLocaleString();
        const change = entry.field_id
          ? `field #${entry.field_id}: "${entry.previous_value ?? ""}" → "${entry.corrected_value ?? ""}"`
          : "job note";
        li.textContent = `[${when}] ${entry.reviewer} · ${change}${entry.note ? ` (${entry.note})` : ""}`;
        historyList.appendChild(li);
      }
    }
  }

  async function loadJobReview(jobId) {
    const flagged = flaggedOnlyInput.checked ? "true" : "false";
    setFeedback(`Loading job #${jobId}…`);
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/review?flagged_only=${flagged}`);
      const data = await response.json();
      if (!response.ok) {
        summaryCard.classList.add("hidden");
        historyCard.classList.add("hidden");
        setFeedback(data.detail || `Failed to load job #${jobId}.`, true);
        return;
      }
      renderReview(data);
      setFeedback(`Loaded job #${jobId}.`);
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
    for (const input of fieldsBody.querySelectorAll("input[data-field-id]")) {
      if (input.value !== input.dataset.initialValue) {
        updates.push({
          field_id: Number(input.dataset.fieldId),
          corrected_value: input.value,
          approved: true,
        });
      }
    }

    const payload = {
      reviewer: document.getElementById("reviewer-name").value.trim() || "operator",
      note: document.getElementById("review-note").value.trim() || null,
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
      document.getElementById("review-note").value = "";
      setFeedback(`Saved review for job #${activeJobId}.`);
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
