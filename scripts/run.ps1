# Start the web UI + API (http://127.0.0.1:8000 by default).
Set-Location (Split-Path $PSScriptRoot -Parent)
.\.venv\Scripts\python -m radar_assistant serve
