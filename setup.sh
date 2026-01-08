#!/bin/bash

# Setup script for MTech Fake News Detection System

echo "=========================================="
echo "MTech Fake News Detection System Setup"
echo "=========================================="

# Create virtual environment
echo "Creating virtual environment..."
python -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Download spaCy model
echo "Downloading spaCy model..."
python -m spacy download en_core_web_sm

# Create necessary directories
echo "Creating directories..."
mkdir -p data/raw data/processed
mkdir -p models
mkdir -p results/predictions
mkdir -p visualizations
mkdir -p reports
mkdir -p logs
mkdir -p mlruns

echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"
echo "2. Run preprocessing: python src/src/preprocessing.py"
echo "3. Train models: python src/training/advanced_trainer.py"
echo "4. Start API: python api/api.py"
echo "5. Launch dashboard: streamlit run dashboard/app.py"
