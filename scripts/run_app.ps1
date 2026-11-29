# DriveSight web app: build the front end when needed, then start the API server that also serves it.
# Run from the repository root:
#     powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 -Rebuild     # force a new front-end build
# Then open http://127.0.0.1:8000
param([switch]$Rebuild, [int]$Port = 8000)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$front = Join-Path $root "frontend"
$index = Join-Path $front "dist\index.html"

# rebuild when asked, when there is no build yet, or when a source file is newer than the build
$stale = $Rebuild -or -not (Test-Path $index)
if (-not $stale) {
    $built = (Get-Item $index).LastWriteTime
    $newer = Get-ChildItem (Join-Path $front "src"), (Join-Path $front "index.html"), (Join-Path $front "package.json") -Recurse -File |
        Where-Object { $_.LastWriteTime -gt $built } | Select-Object -First 1
    $stale = $null -ne $newer
}

if ($stale) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw "Node.js (npm) is required to build the front end: https://nodejs.org" }
    Push-Location $front
    try {
        if (-not (Test-Path "node_modules")) {
            Write-Host "=== Installing front-end dependencies ===" -ForegroundColor Cyan
            npm install --no-audit --no-fund
            if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
        }
        Write-Host "=== Building the front end ===" -ForegroundColor Cyan
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "front-end build failed" }
    }
    finally { Pop-Location }
}

Write-Host ""
Write-Host "=== DriveSight is starting on http://127.0.0.1:$Port  (Ctrl+C to stop) ===" -ForegroundColor Green
Set-Location $root
python -m uvicorn app.server:app --host 127.0.0.1 --port $Port
