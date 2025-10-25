import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="📊 Data Analysis", page_icon="📊")

st.title("📊 Boston Housing Data Analysis")

try:
    # Load data
    data = pd.read_csv('data/BostonHousing.csv')
    
    st.header("📈 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Houses", len(data))
    with col2:
        st.metric("Average Price", f"${data['medv'].mean()*1000:,.0f}")
    with col3:
        st.metric("Price Range", f"${data['medv'].min()*1000:,.0f} - ${data['medv'].max()*1000:,.0f}")
    
    st.header("🏠 Price Distribution")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data['medv'], bins=30, kde=True, ax=ax)
    ax.set_xlabel('House Price ($1000s)')
    ax.set_ylabel('Number of Houses')
    ax.set_title('Distribution of House Prices in Boston Area')
    st.pyplot(fig)
    
    st.header("🔗 Feature Correlations")
    # Select numeric columns for correlation
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr = data[numeric_cols].corr()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)
    
    st.header("📊 Feature vs Price Analysis")
    feature = st.selectbox("Select feature to analyze", 
                          [col for col in data.columns if col != 'medv'])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x=data[feature], y=data['medv'], ax=ax)
    ax.set_xlabel(feature)
    ax.set_ylabel('House Price ($1000s)')
    ax.set_title(f'{feature} vs House Price')
    st.pyplot(fig)
    
    # Show detailed statistics
    st.header("📋 Detailed Statistics")
    st.subheader("Dataset Info")
    st.write(f"Shape: {data.shape}")
    st.write(f"Features: {list(data.columns)}")
    
    st.subheader("Price Statistics")
    price_stats = data['medv'].describe()
    st.write(price_stats)
    
    st.subheader("Sample Data")
    st.dataframe(data.head(10))
    
except FileNotFoundError:
    st.error("❌ BostonHousing.csv not found in data folder!")
    st.info("💡 Upload the Boston Housing dataset to see analysis.")
except Exception as e:
    st.error(f"❌ Error loading data: {e}")