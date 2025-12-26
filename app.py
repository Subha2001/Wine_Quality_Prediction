import streamlit as st
import os
import numpy as np
from src.mlProject.pipeline.prediction import PredictionPipeline

# Page configuration
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #722F37;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #722F37 0%, #A94442 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-score {
        font-size: 3rem;
        font-weight: bold;
    }
    .stButton>button {
        background-color: #722F37;
        color: white;
        width: 100%;
        padding: 0.75rem;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #A94442;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Load prediction pipeline (cached)
@st.cache_resource
def load_prediction_pipeline():
    try:
        return PredictionPipeline()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Main header
st.markdown('<h1 class="main-header">🍷 Wine Quality Prediction</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict wine quality based on chemical properties</p>', unsafe_allow_html=True)

# Sidebar for training
with st.sidebar:
    st.header("🔧 Model Training")
    st.markdown("---")
    
    if st.button("🚀 Train Model", use_container_width=True):
        with st.spinner("Training in progress..."):
            os.system("python main.py")
            st.cache_resource.clear()
        st.success("✅ Training Completed!")
        st.rerun()
    
    st.markdown("---")
    st.header("ℹ️ About")
    st.markdown("""
    This app uses an **ElasticNet** regression model 
    to predict wine quality scores (0-10) based on 
    physicochemical properties.
    
    **Model Features:**
    - Fixed & Volatile Acidity
    - Citric Acid & Residual Sugar
    - Chlorides & Sulfur Dioxide
    - Density, pH, Sulphates
    - Alcohol Content
    """)

# Check if model exists
pipeline = load_prediction_pipeline()

if pipeline is None:
    st.warning("⚠️ Model not found! Please train the model first using the sidebar button.")
    st.info("Click **'🚀 Train Model'** in the sidebar to train the prediction model.")
else:
    st.success("✅ Model loaded successfully!")
    
    # Create input form
    st.markdown("### 📝 Enter Wine Properties")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fixed_acidity = st.number_input(
            "Fixed Acidity", 
            min_value=0.0, max_value=20.0, value=7.4, step=0.1,
            help="Amount of fixed acids (g/dm³)"
        )
        volatile_acidity = st.number_input(
            "Volatile Acidity", 
            min_value=0.0, max_value=2.0, value=0.7, step=0.01,
            help="Amount of volatile acids (g/dm³)"
        )
        citric_acid = st.number_input(
            "Citric Acid", 
            min_value=0.0, max_value=1.0, value=0.0, step=0.01,
            help="Amount of citric acid (g/dm³)"
        )
        residual_sugar = st.number_input(
            "Residual Sugar", 
            min_value=0.0, max_value=20.0, value=1.9, step=0.1,
            help="Amount of residual sugar (g/dm³)"
        )
        chlorides = st.number_input(
            "Chlorides", 
            min_value=0.0, max_value=1.0, value=0.076, step=0.001,
            help="Amount of chlorides (g/dm³)"
        )
        free_sulfur_dioxide = st.number_input(
            "Free Sulfur Dioxide", 
            min_value=0.0, max_value=100.0, value=11.0, step=1.0,
            help="Free SO₂ (mg/dm³)"
        )
    
    with col2:
        total_sulfur_dioxide = st.number_input(
            "Total Sulfur Dioxide", 
            min_value=0.0, max_value=300.0, value=34.0, step=1.0,
            help="Total SO₂ (mg/dm³)"
        )
        density = st.number_input(
            "Density", 
            min_value=0.9, max_value=1.1, value=0.9978, step=0.0001,
            format="%.4f",
            help="Density (g/cm³)"
        )
        pH = st.number_input(
            "pH", 
            min_value=2.5, max_value=4.5, value=3.51, step=0.01,
            help="pH level"
        )
        sulphates = st.number_input(
            "Sulphates", 
            min_value=0.0, max_value=2.0, value=0.56, step=0.01,
            help="Amount of sulphates (g/dm³)"
        )
        alcohol = st.number_input(
            "Alcohol", 
            min_value=8.0, max_value=15.0, value=9.4, step=0.1,
            help="Alcohol content (%)"
        )
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔮 Predict Wine Quality", use_container_width=True):
        # Prepare input data
        input_data = np.array([[
            fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
            chlorides, free_sulfur_dioxide, total_sulfur_dioxide,
            density, pH, sulphates, alcohol
        ]])
        
        try:
            # Make prediction
            prediction = pipeline.predict(input_data)[0]
            
            # Display result
            st.markdown("### 🎯 Prediction Result")
            
            # Determine quality category
            if prediction >= 7:
                quality_emoji = "🏆"
                quality_label = "Excellent"
                quality_color = "#28a745"
            elif prediction >= 6:
                quality_emoji = "👍"
                quality_label = "Good"
                quality_color = "#5cb85c"
            elif prediction >= 5:
                quality_emoji = "👌"
                quality_label = "Average"
                quality_color = "#f0ad4e"
            else:
                quality_emoji = "👎"
                quality_label = "Below Average"
                quality_color = "#d9534f"
            
            # Display prediction in styled box
            st.markdown(f"""
            <div class="prediction-box">
                <div class="prediction-score">{prediction:.2f}</div>
                <div style="font-size: 1.5rem; margin-top: 0.5rem;">
                    {quality_emoji} {quality_label}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Additional info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Score", f"{prediction:.2f}/10")
            with col2:
                st.metric("Quality", quality_label)
            with col3:
                st.metric("Confidence", "High" if 4 <= prediction <= 8 else "Moderate")
            
            # Interpretation
            st.info(f"""
            **Interpretation:** 
            - Wine quality scores range from 0 (very bad) to 10 (excellent)
            - Your wine scored **{prediction:.2f}** which is considered **{quality_label.lower()}**
            - {'This wine has excellent chemical properties!' if prediction >= 7 else 
               'This wine has good balanced properties.' if prediction >= 6 else 
               'This wine has average properties.' if prediction >= 5 else 
               'Consider adjusting some chemical properties for better quality.'}
            """)
            
        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>Built with ❤️ using Streamlit | Wine Quality Prediction ML Project</p>",
    unsafe_allow_html=True
)
