$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $stages = @(
        ,@("calibration.py")
        ,@("instrument_check.py")
        ,@("sampling_check.py","directions")
        ,@("train.py")
        ,@("blind.py","predict")
        ,@("blind.py","score")
        ,@("sampling_check.py","grid")
        ,@("report.py")
    )
    foreach ($stage in $stages) {
        & python -B -u @stage
        if ($LASTEXITCODE -ne 0) { throw "Experiment failed at $stage" }
    }
}
finally {
    Pop-Location
}

