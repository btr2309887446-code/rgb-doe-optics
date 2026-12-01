$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:OPENBLAS_NUM_THREADS = '1'
    function Invoke-Stage([string]$script, [string[]]$stageArgs = @()) {
        python -B -u $script @stageArgs
        if ($LASTEXITCODE -ne 0) { throw "Failed $script $stageArgs" }
    }
    Invoke-Stage 'phase_search.py'
    Invoke-Stage 'feedback_phase.py'
    Invoke-Stage 'controls.py'
    Invoke-Stage 'ports.py'
    Invoke-Stage 'count_feedback.py'
    Invoke-Stage 'confirm.py'
    Invoke-Stage 'sampling.py'
    Invoke-Stage 'directions.py'
    foreach ($phase in @('prepare','predict','score')) { Invoke-Stage 'blind_audit.py' @($phase) }
    Invoke-Stage 'report.py'
} finally {
    Pop-Location
}

