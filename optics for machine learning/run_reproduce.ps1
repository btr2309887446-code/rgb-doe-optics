$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -u src/optical_ml.py --stage all
if ($LASTEXITCODE -ne 0) { throw 'Simulation failed' }
python src/make_report.py
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
python src/audit.py
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
