import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(page_title="🎯 Model Performance", page_icon="🎯")

st.title("🎯 Model Performance Analysis")

try:
    # Load model and test data
    model = joblib.load('models/xgboost_model.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    test_data = pd.read_csv('data/BostonHousing.csv')
    
    # Make predictions on test set
    X_test = test_data.drop('medv', axis=1)
    X_test_processed = preprocessor.transform(X_test)
    predictions = model.predict(X_test_processed)
    
    # Calculate metrics
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    r2 = r2_score(test_data['medv'], predictions)
    rmse = (mean_squared_error(test_data['medv'], predictions))**0.5
    mae = mean_absolute_error(test_data['medv'], predictions)
    
    st.header("📊 Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("R² Score", f"{r2:.4f}")
    with col2:
        st.metric("RMSE", f"${rmse*1000:.0f}")
    with col3:
        st.metric("MAE", f"${mae*1000:.0f}")
    with col4:
        st.metric("Accuracy", f"{r2*100:.1f}%")
    
    # Create performance visualization
    st.header("📈 Prediction Analysis")
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    
    # Actual vs Predicted
    ax1.scatter(test_data['medv'], predictions, alpha=0.6)
    ax1.plot([0, 50], [0, 50], 'r--')
    ax1.set_xlabel('Actual Price ($1000s)')
    ax1.set_ylabel('Predicted Price ($1000s)')
    ax1.set_title('Actual vs Predicted')
    ax1.grid(True, alpha=0.3)
    
    # Error distribution
    errors = test_data['medv'] - predictions
    ax2.hist(errors, bins=30, alpha=0.7)
    ax2.set_xlabel('Prediction Error ($1000s)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Prediction Error Distribution')
    ax2.grid(True, alpha=0.3)
    
    # Error vs Price
    ax3.scatter(test_data['medv'], np.abs(errors), alpha=0.6)
    ax3.set_xlabel('Actual Price ($1000s)')
    ax3.set_ylabel('Absolute Error ($1000s)')
    ax3.set_title('Error vs Price')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Show worst predictions
    st.header("⚠️ Largest Prediction Errors")
    test_data_copy = test_data.copy()
    test_data_copy['predicted'] = predictions
    test_data_copy['error'] = test_data_copy['medv'] - test_data_copy['predicted']
    test_data_copy['abs_error'] = test_data_copy['error'].abs()
    
    worst_predictions = test_data_copy.nlargest(5, 'abs_error')[['medv', 'predicted', 'abs_error']]
    worst_predictions.columns = ['Actual', 'Predicted', 'Error']
    st.dataframe(worst_predictions)
    
    # Show best predictions
    st.header("✅ Best Predictions")
    best_predictions = test_data_copy.nsmallest(5, 'abs_error')[['medv', 'predicted', 'abs_error']]
    best_predictions.columns = ['Actual', 'Predicted', 'Error']
    st.dataframe(best_predictions)
    
    # Model feature importance (if available)
    try:
        if hasattr(model, 'feature_importances_'):
            st.header("🔍 Feature Importance")
            feature_names = ['crim', 'zn', 'indus', 'chas', 'nox', 'rm', 'age', 'dis', 'rad', 'tax', 'ptratio', 'b', 'lstat']
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(importance_df['Feature'], importance_df['Importance'])
            ax.set_xlabel('Importance')
            ax.set_title('Feature Importance')
            st.pyplot(fig)
    except:
        st.info("Feature importance not available for this model type")
    
except FileNotFoundError as e:
    st.error(f"❌ Required files not found: {e}")
    st.info("💡 Make sure you have trained the model and have BostonHousing.csv in the data folder.")
except Exception as e:
    st.error(f"❌ Error in analysis: {e}")
    st.write("Please ensure the model is trained and data files are available.")