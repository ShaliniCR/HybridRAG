# One-click local start on Windows: checks .env, installs what is missing, opens backend + frontend.
#   powershell -ExecutionPolicy Bypass -File .\start-windows.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .env)) {
    Copy-Item .env.template .env
    Write-Host "Created .env from .env.template. Fill in MONGODB_URI, ANTHROPIC_API_KEY and GEMINI_API_KEY, then run this again." -ForegroundColor Yellow
    notepad .env
    exit 1
}
if (-not (Test-Path venv\Scripts\python.exe)) {
    python -m venv venv
}
& venv\Scripts\python.exe -m pip install -q -r requirements.txt
if (-not (Test-Path frontend\node_modules)) {
    Push-Location frontend
    npm install
    Pop-Location
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$PSScriptRoot'; venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$PSScriptRoot\frontend'; npm run dev"
Start-Sleep -Seconds 6
Start-Process "http://localhost:5173"
Write-Host "Backend: http://localhost:8000/api/health   Frontend: http://localhost:5173" -ForegroundColor Green
Write-Host "Check everything end to end:  venv\Scripts\python.exe scripts\smoke_test.py" -ForegroundColor Green
