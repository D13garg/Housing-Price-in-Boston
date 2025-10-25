# 🏠 Housing Price Prediction using XGBoost

This project replicates the experiment from **"Housing Price Prediction via Improved Machine Learning Techniques" (Truong et al., 2020)** using the XGBoost model.

## 📁 Project Structure
```
house-prediction/
├── src/                    # Source code
│   ├── __init__.py        # Package initialization
│   ├── data_preprocessing.py  # Data loading and preprocessing
│   ├── train_model.py     # Model training
│   └── test_model.py      # Model testing and evaluation
├── data/                  # Datasets and predictions
├── models/                # Saved models and preprocessors
├── visuals/               # Plots and charts
├── docs/                  # Reports and references
├── main.py               # Main entry point
├── setup.py              # Package setup
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## 🚀 Quick Start

### Option 1: Using Main Script (Recommended)
```bash
# Install dependencies
pip install -r requirements.txt

# Run complete pipeline (train + test)
python main.py --mode full

# Or run specific modes
python main.py --mode train    # Only training
python main.py --mode test     # Only testing
```

### Option 2: Individual Scripts
```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python src/train_model.py

# Test model
python src/test_model.py
```

### Option 3: Package Installation
```bash
# Install as package
pip install -e .

# Run using console script
housing-prediction --mode full
```

## 📊 Output
- **Model Performance Metrics**: RMSLE, R², RMSE, MAE
- **Visualization**: Actual vs predicted housing prices scatter plot
- **Saved Model**: `models/xgboost_model.pkl` and `models/preprocessor.pkl`
- **Predictions**: `data/predicted_prices.csv` with detailed error analysis

## 🔧 Configuration
You can customize the pipeline using command-line arguments:

```bash
python main.py --help  # See all available options

# Example with custom parameters
python main.py \
  --mode full \
  --train-data data/my_train_data.csv \
  --test-data data/my_test_data.csv \
  --target-col price
```

## 📈 Features
- ✅ **Robust Error Handling**: Comprehensive validation and error messages
- ✅ **Logging**: Detailed logging throughout the pipeline
- ✅ **Flexible Input**: Support for local files and URLs
- ✅ **Comprehensive Metrics**: Multiple evaluation metrics
- ✅ **Professional Visualization**: High-quality plots with proper formatting
- ✅ **Modular Design**: Clean separation of concerns
- ✅ **Package Structure**: Proper Python package with setup.py

## 🎯 Model Performance
The XGBoost model is optimized with the following hyperparameters:
- Learning Rate: 0.1
- Estimators: 200
- Min Child Weight: 2
- Subsample: 1.0
- Colsample by Tree: 0.8
- Regularization: λ=0.45, α=0, γ=0.5

## 📚 References
- Truong, Q., Nguyen, M., Dang, H., & Mei, B. (2020). Housing Price Prediction via Improved Machine Learning Techniques.
- Dataset: [Boston Housing Dataset](https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv)
