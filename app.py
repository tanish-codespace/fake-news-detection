import streamlit as st
import base64

# Inject custom CSS
def load_css():
    with open("styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)

load_css()

# Hero Section
col1, col2 = st.columns([2, 1])
with col1:
    st.markdown("""
    # 📰 Fake News Detector
    **AI-Powered Truth Verification**
    
    Verify news instantly with our ML model trained on thousands of articles.
    """)
with col2:
    st.markdown("![Hero Image](https://via.placeholder.com/300x200/1f77b4/ffffff?text=Fake+News+Detector)")
    st.info("🚀 Ready to detect!")

# Features
st.subheader("✨ Key Features")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Text Analysis", "✅ Real/Fake", "Instant")
with col2:
    st.metric("URL Fetch", "🌐 Articles", "Auto-Extract")
with col3:
    st.metric("Confidence", "📊 95%", "% Score")

feature_col1, feature_col2 = st.columns(2)
with feature_col1:
    st.success("""
    - Enter news text directly
    - URL to article extraction
    - Confidence scoring
    """)
with feature_col2:
    st.info("""
    - History of checks
    - Responsive design
    - Deployed & secure
    """)

# Sidebar
with st.sidebar:
    st.markdown("### 📱 Navigation")
    st.markdown("**Pages:**")
    st.markdown("- 🧠 Detection")
    st.markdown("- 🌐 URL Checker")
    st.markdown("- 📋 History")
    st.markdown("---")
    st.markdown("**About:**")
    st.markdown("Built with Streamlit + ML")
    st.caption("👨‍💻 BLACKBOXAI")

st.markdown("---")
st.markdown("## Ready to start? Choose a page from the sidebar!")
