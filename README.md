# inspection-to-excel

A FastAPI web application for converting scanned or photographed inspection sheets (images or PDFs) into validated Excel workbooks, with an optional Google Sheets export and human-in-the-loop review workflow.

> **Status:** Initial scaffold complete. API routes, SQLModel persistence, Gemini client wrapper, structured JSON logging, and frontend pages are wired up. Pipeline stage implementations (`app/pipeline/`) and Google Sheets export (`app/services/google_sheets.py`) are currently stubs with docstrings.

## Project Structure

- `app/main.py` — FastAPI app factory, request-ID middleware, JSON error handlers, static page routes.
- `app/config.py` — Environment settings loaded via `python-dotenv`.
- `app/logging_config.py` — Structured JSON logging to console and rotating `logs/app.log`.
- `app/database.py` — SQLModel engine (SQLite with WAL + foreign keys) and session helpers.
- `app/models.py` — SQLModel tables (`Job`, `Cell`, `AuditLog`) with automatic audit logging hooks.
- `app/schemas.py` — Pydantic request/response schemas.
- `app/api/` — Upload/job (`uploads.py`), review (`reviews.py`), and export (`reports.py`) endpoints.
- `app/pipeline/` — Stubs for `preprocess`, `gemini_reader`, `validator`, `second_pass`, and `excel_writer`.
- `app/services/` — Thread-safe `GeminiClient` (`google-genai`, `gemini-2.5-flash-lite`) with rate limiting/retries and optional `GoogleSheetsService` stub.
- `app/static/` — Lightweight HTML, vanilla JS, and CSS for Upload (`/`) and Review (`/review`).
- `rules/` — Per-sheet-type `rules.json` definitions.
- `templates/` — Reserved for Jinja2 server templates if needed.
- `uploads/`, `output/` — Local runtime storage (gitignored).
- `tests/` — Automated pytest smoke tests.

## Quick Start

Requires **Python 3.11+**.

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY (and optional GOOGLE_SHEETS_CREDENTIALS_JSON)

# 4. Run the server
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the upload page, http://localhost:8000/review for the review interface, or http://localhost:8000/docs for interactive OpenAPI documentation.

## Key Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Health check and integration readiness |
| `POST` | `/api/upload` | Upload an image/PDF and create a job |
| `GET` | `/api/jobs` | List inspection jobs (paginated) |
| `GET` | `/api/jobs/{id}` | Job details including pages and fields |
| `GET` | `/api/jobs/{id}/review` | Fields and review audit log |
| `POST` | `/api/jobs/{id}/review` | Submit human corrections/approvals |
| `GET` | `/api/jobs/{id}/export.xlsx` | Download generated Excel workbook |
| `GET` | `/api/jobs/{id}/sheets` | Google Sheets configuration status |
| `POST` | `/api/jobs/{id}/sheets` | Export job tabs to Google Sheets (returns URL) |

## Optional: Google Sheets Credentials Setup

1. Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, and enable the **Google Sheets API**.
2. Go to **IAM & Admin → Service Accounts**, create a service account, and create a **JSON key**.
3. Save the key file locally (outside git, e.g., `secrets/sheets-sa.json`) and set `GOOGLE_SHEETS_CREDENTIALS_JSON` in `.env` to either the **file path** or the **raw JSON string**:
   ```dotenv
   GOOGLE_SHEETS_CREDENTIALS_JSON=C:/path/to/sheets-sa.json
   ```
4. Restart the server and click **Export to Sheets** on any job to create a spreadsheet and display its URL. If unset, `POST /api/jobs/{id}/sheets` returns HTTP `400` with a clear configuration message.

## Running Tests

```powershell
pytest
```
