# One-click local launcher for Windows (reuses conda `pytorch` env on GPU)
$ErrorActionPreference = "Stop"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:HF_ENDPOINT = "https://hf-mirror.com"

$py = "D:\Anaconda\envs\pytorch\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "[WARN] $py not found, falling back to python on PATH." -ForegroundColor Yellow
    $py = "python"
}

if (-not (Test-Path "artifacts\models\depression_bundle.joblib")) {
    Write-Host "[INFO] Model bundle not found. Running training pipeline first..." -ForegroundColor Cyan
    & $py -m src.train
}

Write-Host "[INFO] Starting Multimodal Depression Assessment Web App at http://localhost:5000 ..." -ForegroundColor Green
& $py app.py
