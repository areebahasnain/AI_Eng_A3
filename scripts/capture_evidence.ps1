# Saves the real terminal output of every part into logs\ (UTF-8), for the report.
# Run from the project root, with Ollama running:   .\scripts\capture_evidence.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force logs | Out-Null

# cmd /c redirects cleanly. PowerShell's own 2>&1 adds noise lines and UTF-16 to the log.
cmd /c "uv run rag-index > logs\00_index.txt 2>&1"
cmd /c "uv run python steps/01_chromadb.py > logs\01_step1_chromadb.txt 2>&1"
cmd /c "uv run python part_a/compare_retrieval.py > logs\02_part_a_compare.txt 2>&1"
cmd /c "uv run python steps/02_mcp_raw.py > logs\03_part_b_raw.txt 2>&1"
cmd /c "uv run python steps/03_mcp_sdk.py > logs\04_part_b_sdk.txt 2>&1"
cmd /c "uv run python demo/run_demo.py --part C --no-pause > logs\05_part_c.txt 2>&1"
cmd /c "uv run python demo/run_demo.py --part D --no-pause > logs\06_part_d.txt 2>&1"
cmd /c "uv run pytest -v > logs\07_pytest.txt 2>&1"

Write-Host "Done. Logs are in the logs folder."
