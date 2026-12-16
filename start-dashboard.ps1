$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    docker compose up --build -d --wait api
    if ($LASTEXITCODE -ne 0) {
        throw "API startup failed. Check docker compose logs api and the build output."
    }
    Start-Process "http://localhost:8000/"
} finally {
    Pop-Location
}
