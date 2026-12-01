$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
$runLock = $null
try {
    $resultDir = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot 'results'))
    $lockPath = Join-Path $resultDir.FullName 'run.lock'
    $runLock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::Write, [IO.FileShare]::None)
    python -B -u run.py
    if ($LASTEXITCODE -ne 0) { throw 'Training or evaluation failed' }
    python -B report.py
    if ($LASTEXITCODE -ne 0) { throw 'Audit or report failed' }
} finally {
    if ($null -ne $runLock) { $runLock.Dispose() }
    Pop-Location
}

