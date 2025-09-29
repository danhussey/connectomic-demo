# COBRE Connectome Classification Demo

This repository contains a machine learning pipeline for classifying brain connectivity patterns using the COBRE (Center for Biomedical Research Excellence) dataset to distinguish between schizophrenia patients and healthy controls.

## 🧠 Overview

The demo implements:
- **Data Download**: Automatic download of COBRE connectome data from Figshare
- **Machine Learning**: XGBoost classifier with hyperparameter optimization
- **Model Interpretability**: SHAP analysis for feature importance
- **Cross-platform Support**: Runs on Mac (CPU/MPS), Linux/Windows (CPU/CUDA)

## 🚀 Quick Start

### Local Mac Execution
```bash
./run_demo.sh
```

### GPU-Accelerated Execution
```bash
./run_gpu.sh
```

### Manual Setup
```bash
# Create virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt

# Run the demo
python cobre_connectome_classification.py
```

## 📋 Requirements

- Python 3.8+
- uv (recommended) or pip
- ~200MB disk space for data download

### Dependencies
- scipy>=1.10.0
- pandas>=1.5.0
- xgboost>=1.7.0
- scikit-learn>=1.3.0
- shap>=0.41.0
- matplotlib>=3.6.0
- requests>=2.28.0

## 🎯 Features

### Device Detection
The code automatically detects and uses the best available compute device:
- **macOS**: MPS (Metal Performance Shaders) for M1/M2 chips, fallback to CPU
- **Linux/Windows**: CUDA for NVIDIA GPUs, fallback to CPU

### Hyperparameter Optimization
- 5-fold stratified cross-validation
- RandomizedSearchCV for efficient parameter search
- Configurable search iterations (10 for local, 50 for GPU)

### Model Evaluation
- Accuracy metrics
- Classification report
- Confusion matrix
- Feature importance visualization

## 📊 Output

The demo generates:
1. **Console Output**: Training progress, model performance metrics
2. **feature_importance.png**: Visualization of the top 20 most important connectivity features
3. **data/**: Downloaded COBRE dataset and generated group labels

## 🔬 Dataset

The COBRE dataset contains:
- Functional connectivity matrices from resting-state fMRI
- 444x444 connectivity features per subject
- Binary classification: Schizophrenia patients vs. healthy controls

*Note: The demo creates sample labels for demonstration. Real COBRE labels would come from the official dataset.*

## ⚡ Performance

### Local Mac (CPU/MPS)
- Training time: ~2-5 minutes
- Memory usage: ~1-2GB
- Recommended for initial testing

### GPU-Accelerated
- Training time: ~1-2 minutes
- Memory usage: ~2-4GB
- Recommended for production runs

## 🛠️ Customization

### Modify Hyperparameter Grid
Edit the `param_grid` dictionary in the Python script:
```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    # Add more parameters...
}
```

### Adjust Search Iterations
- Local runs: `n_iter=10` (faster)
- GPU runs: `n_iter=50` (more thorough)

## 📈 Next Steps

1. **Scale to Real Data**: Replace sample labels with actual COBRE group assignments
2. **Add Validation**: Implement nested cross-validation for unbiased performance estimates
3. **Feature Engineering**: Explore network-based features (modularity, centrality measures)
4. **Advanced Models**: Try ensemble methods or deep learning approaches

## 🤝 Contributing

Feel free to submit issues or pull requests to improve the demo!

## 📄 License

This demo is provided for educational and research purposes.