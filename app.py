# app.py
# This is the main web application file.
# Run it with: streamlit run app.py

import streamlit as st      # For building the web UI
import joblib               # For loading saved model files
import matplotlib.pyplot as plt  # For drawing charts
import os                   # For checking if files exist
from utils import clean_text, get_suspicious_keywords, highlight_keywords


# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
# This must be the FIRST Streamlit command in the file.

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered"
)


# ─────────────────────────────────────────────
# CUSTOM CSS FOR DARK MODERN UI
# ─────────────────────────────────────────────
st.markdown("""
    <style>
    /* Overall app background */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Main title */
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #888888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    /* Result boxes */
    .result-fake {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b44);
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    
    .result-real {
        background: linear-gradient(135deg, #00c85322, #00c85344);
        border: 2px solid #00c853;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    
    /* Result text */
    .result-text {
        font-size: 2rem;
        font-weight: 800;
    }
    
    /* Confidence text */
    .confidence-text {
        font-size: 1.1rem;
        margin-top: 0.5rem;
        color: #cccccc;
    }
    
    /* Keyword warning box */
    .keyword-box {
        background-color: #1e1e2e;
        border-left: 4px solid #ffcc00;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Stats row */
    .stats-label {
        color: #888888;
        font-size: 0.85rem;
    }

    /* ─── ADD THIS NEW PART HERE ─── */

    /* Analyze button styling */
    div.stButton > button {
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        font-size: 1.1rem;
        font-weight: 700;
        border-radius: 10px;
        cursor: pointer;
        width: 100%;
        transition: 0.3s ease;
    }

    /* Button hover effect */
    div.stButton > button:hover {
        background: linear-gradient(90deg, #7b2ff7, #00d2ff);
        transform: scale(1.03);
    }

    </style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD MODEL AND VECTORIZER
# ─────────────────────────────────────────────

@st.cache_resource   # Cache so it only loads once (faster reruns)
def load_model():
    """
    Loads the trained model and vectorizer from disk.
    Returns None, None if files are missing.
    """
    # Check if both files exist
    if not os.path.exists('model.pkl'):
        return None, None
    if not os.path.exists('vectorizer.pkl'):
        return None, None
    
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_model()


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.markdown('<div class="main-title">🔍 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Paste any news article below and our AI will analyze it instantly.</div>', unsafe_allow_html=True)

st.divider()


# ─────────────────────────────────────────────
# ERROR: MODEL FILES MISSING
# ─────────────────────────────────────────────

if model is None or vectorizer is None:
    st.error("⚠️ Model files not found!")
    st.info("""
    **To fix this:**
    1. Make sure `Fake.csv` and `True.csv` are in the `data/` folder
    2. Open your terminal and run: `python train_model.py`
    3. Wait for training to complete
    4. Refresh this page
    """)
    st.stop()   # Stop the app here — don't show anything else


# ─────────────────────────────────────────────
# NEWS INPUT AREA
# ─────────────────────────────────────────────

st.markdown("### 📰 Paste Your News Article")

news_input = st.text_area(
    label="",
    placeholder="Paste the news article text here... (minimum 20 words recommended)",
    height=200,
    key="news_input"
)

# Show word count below text area
if news_input:
    word_count = len(news_input.split())
    st.caption(f"📝 Word count: **{word_count}**")


# ─────────────────────────────────────────────
# ANALYZE BUTTON
# ─────────────────────────────────────────────

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_clicked = st.button("🔍 Analyze Article", use_container_width=True)


# ─────────────────────────────────────────────
# PREDICTION LOGIC
# ─────────────────────────────────────────────

if analyze_clicked:
    
    # ── Error: Empty input ──
    if not news_input.strip():
        st.warning("⚠️ Please paste some news text before clicking Analyze.")
        st.stop()
    
    # ── Error: Too short ──
    word_count = len(news_input.split())
    if word_count < 10:
        st.warning(f"⚠️ Your text is too short ({word_count} words). Please paste at least 10 words for a reliable prediction.")
        st.stop()
    
    # ── Run prediction ──
    with st.spinner("🤖 Analyzing article..."):
        
        # Step 1: Clean the input text
        cleaned = clean_text(news_input)
        
        # Step 2: Convert text to numbers using TF-IDF
        vectorized = vectorizer.transform([cleaned])
        
        # Step 3: Get prediction (0 = FAKE, 1 = REAL)
        prediction = model.predict(vectorized)[0]
        
        # Step 4: Get probability scores
        # predict_proba returns [prob_fake, prob_real]
        probabilities = model.predict_proba(vectorized)[0]
        fake_prob = probabilities[0] * 100   # Probability it's fake (%)
        real_prob = probabilities[1] * 100   # Probability it's real (%)
        
        # Step 5: Find suspicious keywords
        suspicious_keywords = get_suspicious_keywords()
        found_keywords = highlight_keywords(news_input, suspicious_keywords)
    
    st.divider()
    st.markdown("## 📊 Analysis Results")
    
    # ── Display Result Box ──
    if prediction == 0:
        # FAKE NEWS
        st.markdown(f"""
        <div class="result-fake">
            <div class="result-text">🚨 FAKE NEWS</div>
            <div class="confidence-text">Confidence: <strong>{fake_prob:.1f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # REAL NEWS
        st.markdown(f"""
        <div class="result-real">
            <div class="result-text">✅ REAL NEWS</div>
            <div class="confidence-text">Confidence: <strong>{real_prob:.1f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)
    
    # ── Stats Row ──
    st.markdown("### 📈 Probability Breakdown")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("🚨 Fake Probability", f"{fake_prob:.1f}%")
    with col2:
        st.metric("✅ Real Probability", f"{real_prob:.1f}%")
    
    # ── Progress Bars ──
    st.markdown("**Fake** 🚨")
    st.progress(fake_prob / 100)
    st.markdown("**Real** ✅")
    st.progress(real_prob / 100)
    
    # ── Pie Chart ──
    st.markdown("### 🥧 Confidence Chart")
    
    fig, ax = plt.subplots(figsize=(4, 4), facecolor='#0e1117')
    ax.set_facecolor('#0e1117')
    
    sizes = [fake_prob, real_prob]
    labels = ['Fake', 'Real']
    colors = ['#ff4b4b', '#00c853']
    explode = (0.05, 0.05)
    
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        explode=explode,
        startangle=90,
        textprops={'color': 'white', 'fontsize': 12}
    )
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    ax.set_title('Fake vs Real Probability', color='white', fontsize=13, pad=15)
    plt.tight_layout()
    
    st.pyplot(fig)
    plt.close()   # Free memory
    
    # ── Suspicious Keywords ──
    if found_keywords:
        st.markdown("### ⚠️ Suspicious Keywords Detected")
        st.markdown(f"""
        <div class="keyword-box">
            <strong style="color: #ffcc00;">⚠️ Warning:</strong> The following words often appear in fake news:<br><br>
            {'  '.join([f'<code>{kw}</code>' for kw in found_keywords])}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.success("✅ No commonly suspicious keywords found in this article.")
    
    # ── Article Stats ──
    st.markdown("### 📋 Article Stats")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📝 Word Count", len(news_input.split()))
    with col2:
        st.metric("🔤 Characters", len(news_input))
    with col3:
        st.metric("📍 Sentences", news_input.count('.') + news_input.count('!') + news_input.count('?'))
    
    # ── Disclaimer ──
    st.divider()
    st.caption("⚠️ **Disclaimer:** This tool uses a machine learning model trained on a specific dataset. It is not 100% accurate. Always verify news from multiple trusted sources.")


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────

st.divider()
st.markdown(
    "<div style='text-align:center; color:#555; font-size:0.8rem;'>Built with ❤️ using Python · Scikit-learn · Streamlit</div>",
    unsafe_allow_html=True
)