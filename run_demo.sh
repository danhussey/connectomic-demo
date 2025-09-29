#!/bin/bash

# COBRE Connectome Classification Demo Runner
# This script sets up the environment and runs the connectomic classification demo

set -e  # Exit on any error

echo "🧠 COBRE Connectome Classification Demo"
echo "======================================="

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    uv venv
fi

# Activate virtual environment and install dependencies
echo "📋 Installing dependencies..."
source .venv/bin/activate
uv pip install -r requirements.txt

# Run the demo
echo "🚀 Running connectome classification demo..."
python cobre_connectome_classification.py

echo "✅ Demo completed successfully!"
echo "📊 Check feature_importance.png for model insights"