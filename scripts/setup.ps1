# One-time setup: virtual env, Python deps, Ollama models. Run from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }

$llm   = (Select-String -Path .env -Pattern '^RA_LLM_MODEL=(.+)$').Matches.Groups[1].Value
$embed = (Select-String -Path .env -Pattern '^RA_EMBED_MODEL=(.+)$').Matches.Groups[1].Value
if (-not $llm)   { $llm = "qwen3.5:4b" }
if (-not $embed) { $embed = "bge-m3" }
ollama pull $llm
ollama pull $embed

.\.venv\Scripts\python -m radar_assistant check
