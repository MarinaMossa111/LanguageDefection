import streamlit as st
import joblib

# 1. Page Configuration
st.set_page_config(page_title="LingoDetect AI", page_icon="🌐", layout="centered")

# Custom CSS for the "INTJ-A" minimalist aesthetic
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #1E1E1E;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #333333;
        color: #00d4ff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 2. Full Language Mapping
lang_map = {
    "en": "English",
    "ar": "Arabic",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "tr": "Turkish",
    "hi": "Hindi",
    "sw": "Swahili",
    "de": "German",
    "nl": "Dutch",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "ta": "Tamil",
    "id": "Indonesian",
    "fa": "Persian",
    "ur": "Urdu",
    "vi": "Vietnamese",
}


# 3. Secure Asset Loading
@st.cache_resource
def load_assets():
    try:
        # These must be in the same folder as app.py
        model = joblib.load("language_detector_model.pkl")
        vectorizer = joblib.load("language_vectorizer.pkl")
        return model, vectorizer
    except Exception as e:
        return None, None


model, vectorizer = load_assets()

# 4. User Interface
st.title("🌐 AI Language Detector")
st.markdown("### Linguistic Pattern Recognition")
st.write(
    "Upload or type text below. The system uses **Multinomial Naive Bayes** and **Character N-grams** to identify the linguistic origin."
)

if model is None:
    st.error("⚠️ Model files (.pkl) not found in the current directory!")
else:
    user_input = st.text_area(
        "Input Text:",
        placeholder="Enter a sentence (e.g., 'أهلاً بك' or 'Hello there')...",
        height=150,
    )

    # 5. Prediction Logic
    if st.button("Analyze Language"):
        clean_input = user_input.strip()

        if not clean_input:
            st.warning("⚠️ Please enter some text to analyze.")

        elif len(clean_input) < 3:
            st.warning("⚠️ Input too short.")
            st.info(
                "To maintain 99% accuracy, please enter at least 3 characters. Short words like 'hi' are often ambiguous across language families."
            )

        else:
            # Vectorization and Prediction
            vec_text = vectorizer.transform([clean_input])
            prediction_code = model.predict(vec_text)[0].lower()

            # Retrieve full name
            full_language = lang_map.get(
                prediction_code, "Unknown Code: " + prediction_code.upper()
            )

            # Display Results
            st.divider()
            st.success("✅ Detection Successful")

            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Detected Language", value=full_language)
            with col2:
                st.metric(label="ISO 639-1 Code", value=prediction_code.upper())

            # Aesthetic feedback for specific scripts
            if prediction_code == "ar":
                st.info("Structural Analysis: Right-to-Left (RTL) script detected.")

# 6. Sidebar / Project Details
st.sidebar.title("Project Metadata")
st.sidebar.markdown("""
**Developer:** Marina  
**Focus:** Computational Neuroscience  
**Methodology:**  
- Feature: Char N-grams (1-3)  
- Classifier: Naive Bayes  
""")

if st.sidebar.button("Reset Session"):
    st.cache_resource.clear()
    st.rerun()
