from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error, mean_squared_error, mean_absolute_error, r2_score
import joblib
from .data_preprocessing import load_and_preprocess_data
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def train_model(train_path, target_col):
    """
    Train XGBoost model for housing price prediction.
    
    Args:
        train_path (str): Path to training data CSV file
        target_col (str): Name of the target column
        
    Returns:
        dict: Model performance metrics
    """
    try:
        logger.info("🚀 Starting model training...")
        
        # Load and preprocess data
        X, y, preprocessor, X_processed = load_and_preprocess_data(train_path, target_col)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y, test_size=0.2, random_state=42
        )
        
        logger.info(f"Training set size: {X_train.shape[0]}")
        logger.info(f"Validation set size: {X_val.shape[0]}")
        
        # Initialize XGBoost model with optimized hyperparameters
        model = XGBRegressor(
            learning_rate=0.1,
            n_estimators=200,
            min_child_weight=2,
            subsample=1,
            colsample_bytree=0.8,
            reg_lambda=0.45,
            reg_alpha=0,
            gamma=0.5,
            random_state=42
        )
        
        logger.info("Training XGBoost model...")
        model.fit(X_train, y_train)
        
        # Make predictions and calculate metrics
        y_pred = model.predict(X_val)
        
        # Calculate comprehensive metrics
        rmsle = np.sqrt(mean_squared_log_error(y_val, np.abs(y_pred)))
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        metrics = {
            'rmsle': rmsle,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        # Log performance
        logger.info("📊 Model Performance Metrics:")
        logger.info(f"  RMSLE: {rmsle:.4f}")
        logger.info(f"  RMSE:  {rmse:.4f}")
        logger.info(f"  MAE:   {mae:.4f}")
        logger.info(f"  R²:    {r2:.4f}")
        
        # Save model and preprocessor
        models_dir = Path('models')
        models_dir.mkdir(exist_ok=True)
        
        joblib.dump(model, models_dir / 'xgboost_model.pkl')
        joblib.dump(preprocessor, models_dir / 'preprocessor.pkl')
        
        logger.info("💾 Model and preprocessor saved successfully!")
        logger.info("✅ Model training completed!")
        
        return metrics
        
    except Exception as e:
        logger.error(f"❌ Error during model training: {e}")
        raise

if __name__ == '__main__':
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    
    # Set up logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    
    train_model('data/train_data.csv', target_col='medv')
