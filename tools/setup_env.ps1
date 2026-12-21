# Proje ortamını kurar: uv, Python 3.12, PyTorch (CUDA 12.8) ve bağımlılıklar.
# Kullanım (proje kökünde):  powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

# Python ve paket önbelleği AppData dışında tutulur
$env:UV_PYTHON_INSTALL_DIR = "$env:USERPROFILE\.uv\python"
$env:UV_CACHE_DIR = "$env:USERPROFILE\.uv\cache"

function Assert-Ok($step) { if ($LASTEXITCODE -ne 0) { throw "Basarisiz adim: $step (cikis kodu $LASTEXITCODE)" } }

Write-Host '[1/4] uv kuruluyor...'
python -m pip install --user --upgrade uv; Assert-Ok 'uv kurulumu'

if (Test-Path .venv) { Write-Host 'Eski .venv siliniyor...'; Remove-Item -Recurse -Force .venv }

Write-Host '[2/4] Python 3.12 kuruluyor...'
python -m uv python install 3.12; Assert-Ok 'Python 3.12'

Write-Host '[3/4] Bagimliliklar kuruluyor (PyTorch ~3 GB, biraz surebilir)...'
python -m uv sync; Assert-Ok 'uv sync'

Write-Host '[4/4] Dogrulama...'
.\.venv\Scripts\python.exe -c "import torch, cv2, ultralytics, supervision as sv; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else '-'); print('opencv', cv2.__version__, '| ultralytics', ultralytics.__version__, '| supervision', sv.__version__)"
Assert-Ok 'dogrulama'
Write-Host 'KURULUM TAMAM'
