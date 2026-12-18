# Prepare an install bundle for an AIR-GAPPED station PC (run on a PC with internet).
# Produces .\offline\wheels with every Python dependency. Copy the whole project folder plus
# the Ollama installer and the Ollama models folder (%USERPROFILE%\.ollama\models) to the target.
# On the target:  python -m venv .venv
#                 .\.venv\Scripts\pip install --no-index --find-links offline\wheels -r requirements.txt
Set-Location (Split-Path $PSScriptRoot -Parent)
python -m pip download -r requirements.txt -d offline\wheels
