import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import logging

logger = logging.getLogger(__name__)

def load_and_preprocess_data(file_path, target_col):
    """
    Load and preprocess data for machine learning.
    
    Args:
        file_path (str): Path to the CSV file
        target_col (str): Name of the target column
        
    Returns:
        tuple: (X, y, preprocessor, X_processed)
    """
    try:
        logger.info(f"Loading data from: {file_path}")
        data = pd.read_csv(file_path)
        
        if target_col not in data.columns:
            raise ValueError(f"Target column '{target_col}' not found in data. Available columns: {list(data.columns)}")
        
        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Target column: {target_col}")
        
        X = data.drop(target_col, axis=1)
        y = data[target_col]
        
        # Identify column types
        num_cols = X.select_dtypes(include=['int64', 'float64']).columns
        cat_cols = X.select_dtypes(include=['object']).columns
        
        logger.info(f"Numerical columns ({len(num_cols)}): {list(num_cols)}")
        logger.info(f"Categorical columns ({len(cat_cols)}): {list(cat_cols)}")
        
        # Create preprocessor
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ])
        
        # Transform data
        X_processed = preprocessor.fit_transform(X)
        logger.info(f"Processed data shape: {X_processed.shape}")
        
        return X, y, preprocessor, X_processed
        
    except FileNotFoundError:
        logger.error(f"Data file not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error in data preprocessing: {e}")
        raise
