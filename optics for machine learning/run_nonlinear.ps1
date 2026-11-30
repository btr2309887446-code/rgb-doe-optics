$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -u src/nonlinear_ml.py --stage all
if ($LASTEXITCODE -ne 0) { throw 'Nonlinear simulation failed' }
python src/report_nonlinear.py
if ($LASTEXITCODE -ne 0) { throw 'Nonlinear report failed' }
python src/make_report.py
if ($LASTEXITCODE -ne 0) { throw 'Project index update failed' }
python src/audit_nonlinear.py
if ($LASTEXITCODE -ne 0) { throw 'Nonlinear audit failed' }
python src/audit.py
if ($LASTEXITCODE -ne 0) { throw 'Project audit failed' }
