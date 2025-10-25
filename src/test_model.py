import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_squared_log_error
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def test_model(test_url, target_col='medv'):
    """
    Test the trained model on new data and generate evaluation metrics and visualizations.
    
    Args:
        test_url (str): URL or path to test data CSV file
        target_col (str): Name of the target column
        
    Returns:
        dict: Model performance metrics on test data
    """
    try:
        logger.info("🧪 Starting model testing...")
        
        # Load trained model and preprocessor
        models_dir = Path('models')
        if not models_dir.exists():
            raise FileNotFoundError("Models directory not found. Please train the model first.")
            
        model_path = models_dir / 'xgboost_model.pkl'
        preprocessor_path = models_dir / 'preprocessor.pkl'
        
        if not model_path.exists() or not preprocessor_path.exists():
            raise FileNotFoundError("Trained model files not found. Please train the model first.")
        
        logger.info("Loading trained model and preprocessor...")
        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)

        # Load test data
        logger.info(f"Loading test data from: {test_url}")
        data_new = pd.read_csv(test_url)
        
        if target_col not in data_new.columns:
            raise ValueError(f"Target column '{target_col}' not found in test data. Available columns: {list(data_new.columns)}")
        
        logger.info(f"Test data shape: {data_new.shape}")
        
        # Prepare test data
        true_y = data_new[target_col]
        X_new = data_new.drop(target_col, axis=1)
        X_new_processed = preprocessor.transform(X_new)

        # Make predictions
        logger.info("Making predictions on test data...")
        y_new_pred = model.predict(X_new_processed)

        # Calculate comprehensive metrics
        r2 = r2_score(true_y, y_new_pred)
        rmse = np.sqrt(mean_squared_error(true_y, y_new_pred))
        mae = mean_absolute_error(true_y, y_new_pred)
        rmsle = np.sqrt(mean_squared_log_error(true_y, np.abs(y_new_pred)))
        
        metrics = {
            'r2': r2,
            'rmse': rmse,
            'mae': mae,
            'rmsle': rmsle
        }

        # Log metrics
        logger.info("📊 Test Set Performance Metrics:")
        logger.info(f"  R²:    {r2:.4f}")
        logger.info(f"  RMSE:  {rmse:.4f}")
        logger.info(f"  MAE:   {mae:.4f}")
        logger.info(f"  RMSLE: {rmsle:.4f}")

        # Create visualization
        logger.info("Creating prediction visualization...")
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=true_y, y=y_new_pred, alpha=0.6, s=50)
        plt.plot([true_y.min(), true_y.max()], [true_y.min(), true_y.max()], 'r--', lw=2, label='Perfect Prediction')
        plt.xlabel('Actual Prices', fontsize=12)
        plt.ylabel('Predicted Prices', fontsize=12)
        plt.title('XGBoost: Predicted vs Actual Housing Prices', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Add R² score to plot
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=plt.gca().transAxes, 
                fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Ensure visuals directory exists
        visuals_dir = Path('visuals')
        visuals_dir.mkdir(exist_ok=True)
        
        plt.tight_layout()
        plt.savefig(visuals_dir / 'prediction_plot.png', dpi=300, bbox_inches='tight')
        logger.info(f"📊 Visualization saved to {visuals_dir / 'prediction_plot.png'}")
        
        # Save predictions
        data_dir = Path('data')
        data_dir.mkdir(exist_ok=True)
        
        predictions_df = pd.DataFrame({
            'Actual_Price': true_y,
            'Predicted_Price': y_new_pred,
            'Error': true_y - y_new_pred,
            'Absolute_Error': np.abs(true_y - y_new_pred)
        })
        
        predictions_df.to_csv(data_dir / 'predicted_prices.csv', index=False)
        logger.info(f"💾 Predictions saved to {data_dir / 'predicted_prices.csv'}")
        
        logger.info("✅ Model testing completed successfully!")
        
        return metrics

    except Exception as e:
        logger.error(f"❌ Error during model testing: {e}")
        raise

if __name__ == '__main__':
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    
    # Set up logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    
    test_url = 'https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv'
    test_model(test_url)
