import os
import requests
import streamlit as st

API_URL = os.getenv("WINE_API_URL", "http://localhost:8000")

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

# Main header
st.markdown('<h1 class="main-header">🍷 Wine Quality Prediction</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict wine quality based on chemical properties</p>', unsafe_allow_html=True)

# Sidebar for operations
with st.sidebar:
    st.header("🔧 Model Operations")
    st.markdown("---")

    st.info(
        "This app is inference-only. Train and approve model artifacts outside the UI before serving predictions."
    )
    st.code("python main.py")
    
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

# Check if the prediction API is reachable
try:
    _health = requests.get(f"{API_URL}/health", timeout=2)
    api_ready = _health.ok and _health.json().get("model_loaded", False)
except requests.exceptions.ConnectionError:
    api_ready = False

if not api_ready:
    st.warning("⚠️ Prediction API is not reachable.")
    st.info(f"Start the API first: `uvicorn api:app --reload` — expected at {API_URL}")
else:
    st.success("✅ Connected to the Wine Quality Prediction API")
    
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
        try:
            # POST to the prediction API endpoint
            response = requests.post(
                f"{API_URL}/predict",
                json={
                    "fixed_acidity": float(fixed_acidity),
                    "volatile_acidity": float(volatile_acidity),
                    "citric_acid": float(citric_acid),
                    "residual_sugar": float(residual_sugar),
                    "chlorides": float(chlorides),
                    "free_sulfur_dioxide": float(free_sulfur_dioxide),
                    "total_sulfur_dioxide": float(total_sulfur_dioxide),
                    "density": float(density),
                    "pH": float(pH),
                    "sulphates": float(sulphates),
                    "alcohol": float(alcohol),
                },
                timeout=10,
            )
            response.raise_for_status()
            prediction = response.json()["prediction"]
            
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
