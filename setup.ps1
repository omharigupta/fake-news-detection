# Setup script for Windows
# MTech Fake News Detection System

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "MTech Fake News Detection System Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# Create virtual environment
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
python -m venv venv

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install requirements
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

# Download spaCy model
Write-Host "Downloading spaCy model..." -ForegroundColor Yellow
python -m spacy download en_core_web_sm

# Create necessary directories
Write-Host "Creating directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path data\raw, data\processed
New-Item -ItemType Directory -Force -Path models
New-Item -ItemType Directory -Force -Path results\predictions
New-Item -ItemType Directory -Force -Path visualizations
New-Item -ItemType Directory -Force -Path reports
New-Item -ItemType Directory -Force -Path logs
New-Item -ItemType Directory -Force -Path mlruns

Write-Host "==========================================" -ForegroundColor Green
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "1. Activate virtual environment: .\venv\Scripts\Activate.ps1"
Write-Host "2. Run preprocessing: python src\src\preprocessing.py"
Write-Host "3. Train models: python src\training\advanced_trainer.py"
Write-Host "4. Start API: python api\api.py"
Write-Host "5. Launch dashboard: streamlit run dashboard\app.py"
