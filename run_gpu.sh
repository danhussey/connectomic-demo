#!/bin/bash

# GPU-Accelerated COBRE Connectome Classification
# This script is optimized for running on GPU-enabled systems

set -e

echo "🚀 GPU-Accelerated COBRE Connectome Classification"
echo "=================================================="

# Check for NVIDIA GPU
if command -v nvidia-smi &> /dev/null; then
    echo "🎯 NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo "⚠️  No NVIDIA GPU detected. Will use CPU or MPS."
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    uv venv
fi

# Activate virtual environment and install dependencies
echo "📋 Installing dependencies..."
source .venv/bin/activate
uv pip install -r requirements.txt

# Set environment variables for better GPU performance
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "🧠 Starting GPU-accelerated training..."
echo "📊 Using optimized hyperparameter search (increased iterations)"

# Create GPU-optimized version with more iterations
python -c "
import sys
with open('cobre_connectome_classification.py', 'r') as f:
    content = f.read()

# Increase n_iter for GPU runs
content = content.replace('n_iter=10', 'n_iter=50')

# Save GPU-optimized version
with open('cobre_connectome_classification_gpu.py', 'w') as f:
    f.write(content)

print('Created GPU-optimized version: cobre_connectome_classification_gpu.py')
"

python cobre_connectome_classification_gpu.py

echo "✅ GPU-accelerated demo completed!"
echo "📈 Performance improvements achieved with accelerated hardware"