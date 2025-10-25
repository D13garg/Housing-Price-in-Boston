# Data Directory

This directory contains datasets and prediction outputs.

## Files

- `sample_train_data.csv` - Sample training data for testing the pipeline
- `predicted_prices.csv` - Model predictions output (generated during testing)

## Usage

For production use, replace `sample_train_data.csv` with your actual training dataset. The dataset should contain:
- Features columns (all except the target column)
- Target column (specified with `--target-col` parameter, default: 'medv')

## Data Format

The CSV files should follow this format:
- First row: column headers
- Subsequent rows: data points
- Target column should contain continuous numerical values (house prices)

