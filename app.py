"""
CineGenre Movie Genre Classifier
"""

import streamlit as st
import json, os, re, pickle, warnings
import numpy as np
import scipy.sparse as sp
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ─────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CineGenre",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Dark"

THEMES = {
    "Dark": {
        "bg": "#0a0a0f",
        "surface": "#111118",
        "card": "#16161f",
        "border": "#2a2a3a",
        "accent": "#e8b84b",
        "accent2": "#c0392b",
        "accent2_deep": "#96281b",
        "text": "#e8e8f0",
        "muted": "#7a7a9a",
    },
    "Light": {
        "bg": "#f5f4ef",
        "surface": "#ece7dd",
        "card": "#fffdf8",
        "border": "#d5ccb8",
        "accent": "#9e6a1d",
        "accent2": "#be4e3c",
        "accent2_deep": "#8f3426",
        "text": "#26211a",
        "muted": "#6a6253",
    },
}

theme = THEMES[st.session_state.theme_mode]
theme_vars = "\n".join([
    f"    --bg:      {theme['bg']};",
    f"    --surface: {theme['surface']};",
    f"    --card:    {theme['card']};",
    f"    --border:  {theme['border']};",
    f"    --accent:  {theme['accent']};",
    f"    --accent2: {theme['accent2']};",
    f"    --accent2-deep: {theme['accent2_deep']};",
    f"    --text:    {theme['text']};",
    f"    --muted:   {theme['muted']};",
    "    --radius:  12px;",
])

# ─────────────────────────────────────────────
# CSS — cinematic dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500&display=swap');

:root {
""" + theme_vars + """
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}

#MainMenu, footer, header { visibility: hidden; }

h1, h2, h3 {
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 2px;
}

textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    caret-color: var(--accent) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important;
}
textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(232,184,75,0.15) !important;
}

::selection {
    background: color-mix(in srgb, var(--accent) 30%, transparent) !important;
}

div[data-testid="stNumberInput"] label p {
    color: var(--muted) !important;
}

div[data-testid="stNumberInput"] [data-baseweb="input"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

div[data-testid="stNumberInput"] [data-baseweb="base-input"] {
    background: var(--card) !important;
}

div[data-testid="stNumberInput"] [data-baseweb="input"] input {
    background: var(--card) !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    opacity: 1 !important;
    caret-color: var(--accent) !important;
}

div[data-testid="stNumberInput"] [data-baseweb="input"] button {
    background: var(--surface) !important;
    color: var(--text) !important;
    border-left: 1px solid var(--border) !important;
}

div[data-testid="stNumberInput"] [data-baseweb="input"] button:hover {
    background: var(--border) !important;
}

div[data-testid="stSidebar"] [data-testid="stToggle"] label p {
    color: var(--text) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent2), var(--accent2-deep)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-family: 'Bebas Neue', sans-serif !important;
    font-size: 18px !important;
    letter-spacing: 2px !important;
    padding: 0.55rem 2.5rem !important;
    transition: transform .15s, box-shadow .15s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(192,57,43,0.4) !important;
}

.stSlider [data-baseweb="slider"] {
    background: transparent !important;
}

.stSlider [data-baseweb="slider"] > div {
    background: transparent !important;
}

.stSlider [role="slider"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    box-shadow: none !important;
}

[data-testid="stSliderThumbValue"] {
    color: var(--text) !important;
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 2px 8px !important;
}

.genre-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 999px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    font-size: 14px;
    margin: 4px;
    border: 1px solid;
    transition: transform .2s;
}
.genre-badge:hover { transform: scale(1.06); }

.result-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px 28px;
    margin-top: 16px;
}

.prob-row { display:flex; align-items:center; margin-bottom:10px; }
.prob-label { width:160px; font-size:13px; color:var(--muted); flex-shrink:0; }
.prob-bar-bg { flex:1; background:var(--border); border-radius:999px; height:8px; overflow:hidden; }
.prob-bar-fill { height:100%; border-radius:999px; transition: width 1s ease; }
.prob-pct { width:44px; text-align:right; font-size:12px; color:var(--muted); }

.hero { text-align:center; padding: 2rem 0 1.5rem; }
.hero h1 { font-size: clamp(2.8rem, 6vw, 5rem); color: var(--accent); margin:0; line-height:1; }
.hero p  { color: var(--muted); font-size:15px; margin-top:6px; }
.hero .divider { width:60px; height:3px; background:var(--accent2); margin:14px auto 0; border-radius:2px; }

.metric-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 20px;
    text-align: center;
}
.metric-box .val { font-family:'Bebas Neue',sans-serif; font-size:2rem; color:var(--accent); }
.metric-box .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:1.5px; }

.sidebar-section { margin-bottom:1.5rem; }
.sidebar-section h4 {
    font-family:'Bebas Neue',sans-serif;
    font-size:1.1rem;
    color:var(--accent);
    letter-spacing:1.5px;
    margin-bottom:8px;
}

.stAlert { background: var(--card) !important; border-color: var(--border) !important; color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Genre color palette (no emojis)
# ─────────────────────────────────────────────
GENRE_COLORS = {
    "Action":                 {"color": "#e74c3c", "bg": "rgba(231,76,60,0.12)"},
    "Adventure":              {"color": "#e67e22", "bg": "rgba(230,126,34,0.12)"},
    "Animation":              {"color": "#e8b84b", "bg": "rgba(232,184,75,0.12)"},
    "Comedy":                 {"color": "#f39c12", "bg": "rgba(243,156,18,0.12)"},
    "Crime":                  {"color": "#e74c3c", "bg": "rgba(231,76,60,0.12)"},
    "Documentary":            {"color": "#7f8c8d", "bg": "rgba(127,140,141,0.12)"},
    "Drama":                  {"color": "#3498db", "bg": "rgba(52,152,219,0.12)"},
    "Family":                 {"color": "#2ecc71", "bg": "rgba(46,204,113,0.12)"},
    "Fantasy":                {"color": "#8e44ad", "bg": "rgba(142,68,173,0.12)"},
    "Horror":                 {"color": "#c0392b", "bg": "rgba(192,57,43,0.15)"},
    "Musical":                {"color": "#e8b84b", "bg": "rgba(232,184,75,0.12)"},
    "Mystery":                {"color": "#9b59b6", "bg": "rgba(155,89,182,0.12)"},
    "Romance":                {"color": "#e91e8c", "bg": "rgba(233,30,140,0.12)"},
    "Science Fiction":        {"color": "#1abc9c", "bg": "rgba(26,188,156,0.12)"},
    "Thriller":               {"color": "#9b59b6", "bg": "rgba(155,89,182,0.12)"},
    "War Film":               {"color": "#95a5a6", "bg": "rgba(149,165,166,0.12)"},
    "Western":                {"color": "#d35400", "bg": "rgba(211,84,0,0.12)"},
}

DEFAULT_GENRE_STYLE = {"color": "#e8b84b", "bg": "rgba(232,184,75,0.12)"}
FALLBACK_GENRES = list(GENRE_COLORS.keys())

MODEL_DIR = "models"


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
try:
    from nltk.tokenize import word_tokenize
    from nltk.stem     import WordNetLemmatizer
    from nltk.corpus   import stopwords
    _lemmatizer = WordNetLemmatizer()
    _stop_words = set(stopwords.words('english')) - {
        'not','no','never','against','before','after',
        'up','down','out','over','under','between'
    }
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

def preprocess_plot(text: str) -> str:
    text = re.sub(r'http\S+|www\S+', '', str(text))
    text = re.sub(r'<.*?>',          '', text)
    text = re.sub(r'[^a-zA-Z\s]',    '', text)
    text = re.sub(r'\s+',            ' ', text).strip()
    if NLTK_AVAILABLE:
        tokens = word_tokenize(text.lower())
        tokens = [_lemmatizer.lemmatize(t) for t in tokens
                  if t not in _stop_words and len(t) >= 2]
        return ' '.join(tokens)
    return text.lower()


# ─────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    paths = {
        "model":      os.path.join(MODEL_DIR, "svm_model_v3.pkl"),
        "tfidf_word": os.path.join(MODEL_DIR, "tfidf_word_v3.pkl"),
        "tfidf_char": os.path.join(MODEL_DIR, "tfidf_char_v3.pkl"),
        "mlb":        os.path.join(MODEL_DIR, "mlb_v3.pkl"),
        "config":     os.path.join(MODEL_DIR, "config_v3.json"),
    }

    # Allow UI to render even if model artifacts are missing.
    config = {"optimal_threshold": 0.30, "version": "3.0"}
    if os.path.exists(paths["config"]):
        with open(paths["config"]) as f:
            config = json.load(f)

    required = ["model", "tfidf_word", "tfidf_char", "mlb"]
    missing = [k for k in required if not os.path.exists(paths[k])]
    if missing:
        return None, None, None, None, config, missing

    with open(paths["model"],      "rb") as f: model      = pickle.load(f)
    with open(paths["tfidf_word"], "rb") as f: tfidf_word = pickle.load(f)
    with open(paths["tfidf_char"], "rb") as f: tfidf_char = pickle.load(f)
    with open(paths["mlb"],        "rb") as f: mlb        = pickle.load(f)

    return model, tfidf_word, tfidf_char, mlb, config, []


# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
def predict_genres(plot_text: str, model, tfidf_word, tfidf_char,
                   mlb, threshold: float):
    clean     = preprocess_plot(plot_text)
    X_word    = tfidf_word.transform([clean])
    X_char    = tfidf_char.transform([clean])
    X         = sp.hstack([X_word, X_char])
    probs     = model.predict_proba(X)[0]
    genres    = list(mlb.classes_)
    pairs     = sorted(zip(genres, probs), key=lambda x: x[1], reverse=True)
    above     = [(g, float(p)) for g, p in pairs if p >= threshold]
    return above if above else [pairs[0]]   # always return at least 1


# ─────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────
with st.spinner("Loading CineGenre …"):
    model, tfidf_word, tfidf_char, mlb, config, missing_files = load_models()

MODELS_READY = len(missing_files) == 0
GENRES = list(mlb.classes_) if MODELS_READY else config.get("genres", FALLBACK_GENRES)
THRESHOLD = float(config.get("optimal_threshold", config.get("threshold", 0.30)))


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 1.5rem'>
      <div style='font-family:Bebas Neue,sans-serif;font-size:1.6rem;
                  color:var(--accent);letter-spacing:3px'>CineGenre</div>
      <div style='font-size:11px;color:var(--muted);letter-spacing:2px;
                  text-transform:uppercase'>Movie Genre Classifier</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section'><h4>Display</h4></div>", unsafe_allow_html=True)
    light_mode = st.toggle(
        "Light mode",
        value=st.session_state.theme_mode == "Light",
    )
    selected_theme = "Light" if light_mode else "Dark"
    if selected_theme != st.session_state.theme_mode:
        st.session_state.theme_mode = selected_theme
        st.rerun()

    st.markdown("<div class='sidebar-section'><h4>Threshold</h4></div>", unsafe_allow_html=True)
    threshold = st.number_input(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=THRESHOLD,
        step=0.05,
        format="%.2f",
        help="Only genres above this confidence score will be shown as predictions.",
    )
    st.caption(f"Current threshold: {threshold:.0%}")

    st.markdown("<div class='sidebar-section'><h4>Model Info</h4>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-size:12px;color:var(--muted);line-height:2.2'>
      <div><b style='color:var(--text)'>Algorithm</b> : SVM + TF-IDF</div>
      <div><b style='color:var(--text)'>Features</b>  : Word + Char n-grams</div>
      <div><b style='color:var(--text)'>Genres</b>    : {len(GENRES)}</div>
      <div><b style='color:var(--text)'>Training set</b> : 73,211 movies</div>
      <div><b style='color:var(--text)'>Version</b>   : {config.get('version','3.0')}</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if not MODELS_READY:
        st.warning(
            "Model files are missing in models/. Theme toggle will work, but predictions are disabled until you add model artifacts."
        )

    st.markdown("<hr style='border-color:var(--border);margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("""
        <div style='font-size:10px;color:var(--muted);text-align:center'>
      Maheer · Dhoom Kumar · Yuvraj
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class='hero'>
  <h1>CINEGENRE</h1>
  <p>Predict movie genres from plot summaries</p>
  <div class='divider'></div>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr style='border-color:var(--border);margin-bottom:20px'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# INPUT / OUTPUT COLUMNS
# ─────────────────────────────────────────────
col_in, col_out = st.columns([1, 1], gap="large")

with col_in:
    st.markdown("<h3 style='margin-bottom:8px'>Enter Plot Summary</h3>",
                unsafe_allow_html=True)

    plot_text = st.text_area(
        label            = "plot_input",
        placeholder      = (
            "Paste or type a movie plot summary here...\n\n"
            "Example: A young orphan discovers he is a wizard and is accepted "
            "into a prestigious school of magic, where he makes friends and enemies "
            "and learns the truth about his parents mysterious deaths."
        ),
        height           = 300,
        label_visibility = "collapsed",
    )

    word_count = len(plot_text.split()) if plot_text.strip() else 0
    char_count = len(plot_text)
    st.markdown(
        f"<div style='font-size:11px;color:var(--muted);margin-top:4px'>"
        f"{word_count} words · {char_count} characters</div>",
        unsafe_allow_html=True
    )

    run_col, clear_col = st.columns([3, 1])
    with run_col:
        predict_btn = st.button("CLASSIFY GENRES", use_container_width=True)
    with clear_col:
        clear_btn = st.button("Clear", use_container_width=True)

    if clear_btn:
        st.rerun()


with col_out:
    st.markdown("<h3 style='margin-bottom:8px'>Predictions</h3>",
                unsafe_allow_html=True)

    if predict_btn:
        if not MODELS_READY:
            st.error("Prediction is disabled because model files are missing in models/.")
        elif not plot_text.strip():
            st.warning("Please enter a plot summary first.")
        elif word_count < 10:
            st.warning("Plot is too short. Please provide at least 10 words.")
        else:
            with st.spinner("Analyzing plot..."):
                results = predict_genres(
                    plot_text, model, tfidf_word, tfidf_char, mlb, threshold
                )

            predicted = [(g, p) for g, p in results if p >= threshold]
            if not predicted:
                predicted = [results[0]]    # show at least top genre

            # ── Genre badges ──
            badge_html = ""
            for genre, prob in predicted:
                style = GENRE_COLORS.get(genre, DEFAULT_GENRE_STYLE)
                badge_html += (
                    f"<span class='genre-badge' "
                    f"style='color:{style['color']};"
                    f"background:{style['bg']};"
                    f"border-color:{style['color']}40'>"
                    f"{genre}</span>"
                )

            st.markdown(
                f"<div style='margin-bottom:16px'>{badge_html}</div>",
                unsafe_allow_html=True
            )

            # ── Probability bars (top 10 genres) ──
            bars_html = ""
            for genre, prob in results[:10]:
                style   = GENRE_COLORS.get(genre, DEFAULT_GENRE_STYLE)
                pct     = int(prob * 100)
                opacity = "1" if prob >= threshold else "0.35"
                bars_html += f"""
                <div class='prob-row' style='opacity:{opacity}'>
                  <div class='prob-label'>{genre}</div>
                  <div class='prob-bar-bg'>
                    <div class='prob-bar-fill'
                         style='width:{pct}%;background:linear-gradient(
                           90deg,{style["color"]}99,{style["color"]})'>
                    </div>
                  </div>
                  <div class='prob-pct'>{pct}%</div>
                </div>"""

            st.markdown(
                f"<div class='result-card'>{bars_html}</div>",
                unsafe_allow_html=True
            )

    else:
        st.markdown("""
        <div class='result-card' style='text-align:center;padding:60px 20px;color:var(--muted)'>
          <div style='font-family:Bebas Neue,sans-serif;font-size:1.4rem;
                      color:var(--border);letter-spacing:2px'>AWAITING PLOT INPUT</div>
          <div style='font-size:13px;margin-top:8px'>
            Enter a movie plot summary and click<br>
            <b style='color:var(--accent)'>CLASSIFY GENRES</b>
          </div>
        </div>
        """, unsafe_allow_html=True)