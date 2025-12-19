param([string]$Port = "8501")
$venv = Join-Path -Path $PSScriptRoot -ChildPath "venv"
$activate = Join-Path -Path $venv -ChildPath "Scripts\Activate.ps1"
if (Test-Path $activate) { . $activate } else { Write-Host "No venv found. Create it with: py -m venv venv"; exit 1 }
pip install --upgrade pip
pip install -r (Join-Path $PSScriptRoot "requirements.txt")
streamlit run (Join-Path $PSScriptRoot "streamlit_app.py") --server.port $Port --server.address 0.0.0.0
