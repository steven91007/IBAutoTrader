$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Push-Location $ProjectRoot
try {
    & $Python -c "import asyncio; from daily_oi_wall_automation import run_daily_oi_wall_automation; asyncio.run(run_daily_oi_wall_automation())"
}
finally {
    Pop-Location
}
