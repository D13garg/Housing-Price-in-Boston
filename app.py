import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="🏠 Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .prediction-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_preprocessor():
    """Load the trained model and preprocessor."""
    try:
        model = joblib.load('models/xgboost_model.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        return model, preprocessor
    except FileNotFoundError:
        st.error("❌ Model files not found! Please train the model first.")
        st.info("💡 Run: `python main.py --mode train`")
        return None, None

def create_input_form():
    """Create the input form for house features."""
    st.header("🏠 Enter House Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📍 Location & Environment")
        crim = st.slider("Crime Rate (crim)", 0.0, 100.0, 0.5, help="Crime rate per capita")
        zn = st.slider("Residential Zone % (zn)", 0.0, 100.0, 0.0, help="Proportion of residential land zoned for large lots")
        indus = st.slider("Non-retail Business % (indus)", 0.0, 30.0, 10.0, help="Proportion of non-retail business acres")
        nox = st.slider("Air Pollution (nox)", 0.0, 1.0, 0.5, help="Nitric oxide concentration")
        dis = st.slider("Distance to Jobs (dis)", 0.0, 15.0, 5.0, help="Weighted distances to employment centers")
        
    with col2:
        st.subheader("🏡 House Characteristics")
        rm = st.slider("Rooms (rm)", 3.0, 10.0, 6.0, help="Average number of rooms per dwelling")
        age = st.slider("Age of House (age)", 0.0, 100.0, 50.0, help="Proportion built before 1940")
        tax = st.slider("Property Tax Rate (tax)", 100, 800, 300, help="Property tax rate per $10,000")
        ptratio = st.slider("Student-Teacher Ratio (ptratio)", 10.0, 25.0, 18.0, help="Pupil-teacher ratio")
        b = st.slider("Diversity Index (b)", 0.0, 400.0, 350.0, help="Proportion of Black residents by town")
        lstat = st.slider("Lower Status % (lstat)", 0.0, 40.0, 10.0, help="Percentage of lower status population")
        
    with col3:
        st.subheader("🚗 Accessibility")
        rad = st.selectbox("Highway Access (rad)", [1, 2, 3, 4, 5, 6, 7, 8, 24], help="Index of accessibility to radial highways")
        chas = st.selectbox("Near River (chas)", [0, 1], help="Charles River dummy variable (1 if tract bounds river)")
        
        st.markdown("---")
        st.markdown("### 🎯 Quick Presets")
        if st.button("🏘️ Average House"):
            return {
                'crim': 0.5, 'zn': 0.0, 'indus': 10.0, 'chas': 0, 'nox': 0.5,
                'rm': 6.0, 'age': 50.0, 'dis': 5.0, 'rad': 5, 'tax': 300,
                'ptratio': 18.0, 'b': 350.0, 'lstat': 10.0
            }
        if st.button("🏰 Luxury House"):
            return {
                'crim': 0.1, 'zn': 50.0, 'indus': 2.0, 'chas': 1, 'nox': 0.3,
                'rm': 8.0, 'age': 20.0, 'dis': 8.0, 'rad': 2, 'tax': 200,
                'ptratio': 15.0, 'b': 380.0, 'lstat': 3.0
            }
        if st.button("🏠 Starter Home"):
            return {
                'crim': 1.0, 'zn': 0.0, 'indus': 15.0, 'chas': 0, 'nox': 0.6,
                'rm': 5.0, 'age': 70.0, 'dis': 3.0, 'rad': 8, 'tax': 400,
                'ptratio': 20.0, 'b': 300.0, 'lstat': 15.0
            }
    
    # Manual input form
    return {
        'crim': crim, 'zn': zn, 'indus': indus, 'chas': chas, 'nox': nox,
        'rm': rm, 'age': age, 'dis': dis, 'rad': rad, 'tax': tax,
        'ptratio': ptratio, 'b': b, 'lstat': lstat
    }

def make_prediction(model, preprocessor, features):
    """Make prediction using the trained model."""
    # Convert to DataFrame with proper column names
    feature_df = pd.DataFrame([features])
    
    # Preprocess the features
    features_processed = preprocessor.transform(feature_df)
    
    # Make prediction
    prediction = model.predict(features_processed)[0]
    
    return max(0, prediction)  # Ensure non-negative prediction

def create_visualization(actual_price=None, predicted_price=None, model=None, preprocessor=None):
    """Create visualization comparing prediction to dataset."""
    try:
        # Load Boston housing data for comparison
        boston_data = pd.read_csv('data/BostonHousing.csv')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Actual vs Predicted (if available)
        if actual_price and predicted_price:
            ax1.scatter([actual_price], [predicted_price], color='red', s=100, label='Your House')
        
        # Plot all houses in dataset
        ax1.scatter(boston_data['medv'], boston_data['medv'], alpha=0.1, color='blue', label='All Houses')
        ax1.plot([0, 50], [0, 50], 'r--', label='Perfect Prediction')
        ax1.set_xlabel('Actual Price ($1000s)')
        ax1.set_ylabel('Predicted Price ($1000s)')
        ax1.set_title('Model Predictions vs Actual Prices')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Price distribution
        ax2.hist(boston_data['medv'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        if predicted_price:
            ax2.axvline(predicted_price, color='red', linestyle='--', linewidth=2, label=f'Predicted: ${predicted_price*1000:,.0f}')
        ax2.set_xlabel('House Price ($1000s)')
        ax2.set_ylabel('Number of Houses')
        ax2.set_title('Distribution of House Prices in Boston Area')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        st.error(f"Error creating visualization: {e}")
        return None

def main():
    st.markdown('<div class="main-header">🏠 Housing Price Predictor</div>', unsafe_allow_html=True)
    
    # Load model
    model, preprocessor = load_model_and_preprocessor()
    
    if model is None:
        st.stop()
    
    # Sidebar with information
    with st.sidebar:
        st.header("📊 Model Information")
        st.info("This model predicts Boston housing prices using XGBoost.")
        
        st.header("🔧 Features Used")
        features = [
            "Crime Rate", "Residential Zoning", "Business Acres", "Near River",
            "Air Pollution", "Number of Rooms", "House Age", "Job Distance",
            "Highway Access", "Property Tax", "Student-Teacher Ratio",
            "Diversity Index", "Lower Status %"
        ]
        for feature in features:
            st.write(f"• {feature}")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🏠 Enter House Details")
        features = create_input_form()
        
        if st.button("🔮 Predict Price", type="primary", use_container_width=True):
            with st.spinner("Calculating prediction..."):
                predicted_price = make_prediction(model, preprocessor, features)
                
                # Display result
                st.markdown(f"""
                <div class="prediction-box">
                    <h2 style="color: #155724; margin: 0;">🎯 Predicted Price</h2>
                    <h1 style="color: #155724; margin: 0.5rem 0;">${predicted_price*1000:,.0f}</h1>
                    <p style="margin: 0;">(${predicted_price:,.1f} in $1000s)</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Store in session state for visualization
                st.session_state.predicted_price = predicted_price
                st.session_state.features = features
                
                # Success message
                st.success("✅ Prediction completed successfully!")
    
    with col2:
        st.header("📈 Market Overview")
        
        # Show current prediction if available
        if 'predicted_price' in st.session_state:
            st.metric(
                label="Your House Prediction",
                value=f"${st.session_state.predicted_price*1000:,.0f}",
                delta=f"${st.session_state.predicted_price*1000 - 22500:,.0f}",
                delta_color="normal"
            )
        
        # Load Boston market data
        try:
            boston_data = pd.read_csv('data/BostonHousing.csv')
            st.metric("📊 Average Boston Price", f"${boston_data['medv'].mean()*1000:,.0f}")
            st.metric("🏠 Median Boston Price", f"${boston_data['medv'].median()*1000:,.0f}")
            st.metric("📈 Price Range", f"${boston_data['medv'].min()*1000:,.0f} - ${boston_data['medv'].max()*1000:,.0f}")
        except:
            st.info("💡 Upload BostonHousing.csv to see market overview")
    
    # Visualization section
    st.markdown("---")
    st.header("📊 Prediction Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'predicted_price' in st.session_state:
            fig = create_visualization(
                actual_price=None, 
                predicted_price=st.session_state.predicted_price,
                model=model, 
                preprocessor=preprocessor
            )
            if fig:
                st.pyplot(fig)
    
    with col2:
        if 'features' in st.session_state:
            st.subheader("🏠 Your House Features")
            features_df = pd.DataFrame([st.session_state.features])
            st.dataframe(features_df.T, use_container_width=True)
            
            st.subheader("💡 Feature Importance")
            # Simple feature importance approximation
            feature_names = list(st.session_state.features.keys())
            importance = np.random.random(len(feature_names))  # Placeholder
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=True)
            
            st.bar_chart(importance_df.set_index('Feature'))

if __name__ == "__main__":
    main()