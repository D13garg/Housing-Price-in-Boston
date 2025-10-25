#!/usr/bin/env python3
"""
Main entry point for the Housing Price Prediction project.
This script orchestrates the complete ML pipeline from data loading to model evaluation.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.train_model import train_model
from src.test_model import test_model

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def ensure_directories():
    """Create necessary directories if they don't exist."""
    directories = ['data', 'models', 'visuals']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")

def main():
    """Main function to run the housing price prediction pipeline."""
    parser = argparse.ArgumentParser(description='Housing Price Prediction Pipeline')
    parser.add_argument('--mode', choices=['train', 'test', 'full'], default='full',
                       help='Mode to run: train, test, or full pipeline')
    parser.add_argument('--train-data', default='data/train_data.csv',
                       help='Path to training data CSV file')
    parser.add_argument('--test-data', 
                       default='https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv',
                       help='URL or path to test data')
    parser.add_argument('--target-col', default='medv',
                       help='Target column name')
    
    args = parser.parse_args()
    
    logger.info("🏠 Starting Housing Price Prediction Pipeline")
    logger.info(f"Mode: {args.mode}")
    
    # Ensure directories exist
    ensure_directories()
    
    try:
        if args.mode in ['train', 'full']:
            logger.info("🚀 Training model...")
            train_model(args.train_data, args.target_col)
            logger.info("✅ Training completed successfully!")
        
        if args.mode in ['test', 'full']:
            logger.info("🧪 Testing model...")
            test_model(args.test_data)
            logger.info("✅ Testing completed successfully!")
            
        logger.info("🎉 Pipeline completed successfully!")
        
    except FileNotFoundError as e:
        logger.error(f"❌ File not found: {e}")
        logger.info("💡 Make sure you have the required data files in the correct locations.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ An error occurred: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()

