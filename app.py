"""
Uber Smart Earner Assistant - Mobile Uber Style UI
"""

import streamlit as st
from datetime import datetime
from src.surge_predictor import SurgePredictor
from src.agent import SmartEarnerAgentAI

st.set_page_config(page_title="Trip Radar", page_icon="🚗", layout="wide")

# Initialize
if 'predictor' not in st.session_state:
    st.session_state.predictor = SurgePredictor()
if 'agent_ai' not in st.session_state:
    st.session_state.agent_ai = SmartEarnerAgentAI()

# Custom CSS for better appearance
st.markdown("""
<style>
    .main .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #000;
    }
    .stButton button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    city = st.selectbox("City", ["Amsterdam", "Rotterdam", "Utrecht", "The Hague"])
    weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rain", "Snow"])
    hour = st.slider("Hour", 0, 23, datetime.now().hour)
    hours_driven = st.slider("Hours Driven", 0.0, 12.0, 4.0, 0.5)
    cancellation_rate_pct = st.slider("Cancellation Rate %", 0.0, 30.0, 10.0, 0.5)
    avg_eph = st.slider("Avg EPH", 15.0, 40.0, 25.0, 0.5)

# Get predictions
city_ids = {"Amsterdam": 3, "Rotterdam": 2, "Utrecht": 1, "The Hague": 4}
weather_encoded = 1 if weather == "Rain" else (2 if weather == "Snow" else 0)

surge = st.session_state.predictor.predict(
    hour=hour,
    city_id=city_ids[city],
    weather=weather_encoded,
    cancellation_rate_pct=cancellation_rate_pct,
    avg_predicted_eph=avg_eph
)

surge_count = min(int(surge), 2)
price = 15.2 * surge

# Header
st.title("← Trip Radar")
st.caption("Smart recommendations for maximum earnings")
st.markdown("---")

# Main content in columns for better layout
col_left, col_right = st.columns([3, 2])

with col_left:
    # Trip Card
    with st.container():
        col1, col2 = st.columns([4, 1])
        with col1:
            st.subheader("UberX")
        with col2:
            st.caption("👁 2")
        
        st.markdown(f"## € {price:.1f}")
        st.caption("★ 4.92")
        
        st.markdown("")
        
        # Location 1
        col1, col2 = st.columns([1, 8])
        with col1:
            st.markdown("### 📍")
        with col2:
            st.markdown(f"**{city} City Center**")
            st.caption("5 min (1.8km) away")
        
        st.markdown("")
        
        # Location 2
        col1, col2 = st.columns([1, 8])
        with col1:
            st.markdown("### ⭕")
        with col2:
            st.markdown("**10 min (9.8km) trip**")
            st.caption("Estimated duration")

with col_right:
    # Surge allocation box
    st.markdown("##### YOUR SURGE ALLOCATION")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Count", f"{surge_count} / 2")
    with col2:
        st.metric("Multiplier", f"{surge:.1f}x")
    
    st.markdown("### ⏱")
    
    st.markdown("")
    
    # Earnings
    st.success(f"💰 Total: € {price:.1f}")
    st.info(f"💵 Your Cut: € {(price * 0.85):.1f}")

# Accept button
st.markdown("---")
st.button("✓ Accept Trip", type="primary", use_container_width=True)

st.markdown("---")

# AI Recommendation
st.subheader("🤖 AI Recommendation")

with st.spinner("Analyzing conditions..."):
    try:
        advice = st.session_state.agent_ai.advise(
            surge=surge,
            hour=hour,
            city=city,
            city_id=city_ids[city],
            weather=weather,
            weather_encoded=weather_encoded,
            cancellation_rate_pct=cancellation_rate_pct,
            avg_eph=avg_eph,
            hours_driven=hours_driven
        )
        
        st.markdown(f"""
        <div style='background-color: #1a1a1a; color: white; padding: 25px; border-radius: 12px; line-height: 1.8; font-size: 15px;'>
            {advice}
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Error: {str(e)}")

st.markdown("---")
st.caption("Uber Smart Earner Assistant | Hackathon 2025")

