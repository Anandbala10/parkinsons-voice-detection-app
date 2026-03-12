import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import tempfile
import parselmouth
from parselmouth.praat import call

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Parkinson's Voice Screener",
    page_icon="🎙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

.stApp {
    background: #080c10;
    color: #e2ddd6;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2.5rem; padding-bottom: 4rem; max-width: 780px; }

/* ── Top bar ── */
.topbar {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 3rem;
}
.topbar-logo {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #3a8f7a;
}
.topbar-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: #2a3a34; padding: 0.2rem 0.6rem;
    border: 1px solid #1a2e28; border-radius: 4px;
}

/* ── Hero ── */
.hero {
    text-align: center;
    margin-bottom: 3rem;
}
.hero-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem; letter-spacing: 0.18em; text-transform: uppercase;
    color: #3a8f7a; margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Instrument Serif', serif;
    font-size: clamp(2.4rem, 6vw, 3.8rem);
    font-weight: 400; line-height: 1.15;
    color: #f0ece6; margin-bottom: 0.8rem;
}
.hero-title em {
    font-style: italic; color: #3a8f7a;
}
.hero-sub {
    font-size: 0.92rem; color: #5a6660;
    line-height: 1.7; max-width: 520px; margin: 0 auto;
}

/* ── Upload zone ── */
.upload-zone {
    background: #0d1419;
    border: 1.5px dashed #1e3030;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 1.5rem;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: #3a8f7a; }
.upload-icon { font-size: 2.8rem; margin-bottom: 0.6rem; }
.upload-title {
    font-size: 1rem; font-weight: 600; color: #c8c4be; margin-bottom: 0.3rem;
}
.upload-hint {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem; color: #2e4040; letter-spacing: 0.06em;
}

/* Streamlit file uploader override */
section[data-testid="stFileUploadDropzone"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}
div[data-testid="stFileUploader"] {
    background: #0d1419;
    border: 1.5px dashed #1e3030;
    border-radius: 16px;
    padding: 1rem;
    transition: border-color 0.2s;
}
div[data-testid="stFileUploader"]:hover { border-color: #3a8f7a; }

/* ── Analyse button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1a4a3a 0%, #0f2e24 100%);
    color: #3a8f7a;
    border: 1px solid #2a6a54;
    border-radius: 10px;
    padding: 0.85rem 2rem;
    font-family: 'Outfit', sans-serif;
    font-weight: 600; font-size: 0.95rem; letter-spacing: 0.04em;
    width: 100%; margin-top: 0.5rem;
    transition: all 0.2s;
}
div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #2a6a54 0%, #1a4a3a 100%);
    color: #7adfc0; border-color: #3a8f7a;
    transform: translateY(-1px);
}

/* ── Feature grid ── */
.feat-grid {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem; margin: 1.2rem 0 1.8rem 0;
}
.feat-cell {
    background: #0d1419; border: 1px solid #141e1e;
    border-radius: 8px; padding: 0.7rem 0.8rem;
}
.feat-name {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: #2e4a44; margin-bottom: 0.2rem;
}
.feat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem; color: #7adfc0;
}

/* ── Processing state ── */
.processing {
    text-align: center; padding: 2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem; color: #3a8f7a; letter-spacing: 0.1em;
}

/* ── Result cards ── */
.result-card {
    border-radius: 16px; padding: 2.2rem 2.2rem 2rem 2.2rem;
    margin-top: 1.5rem; text-align: center;
}
.result-pos { background: #140a0a; border: 1px solid #6a2020; }
.result-neg { background: #0a140e; border: 1px solid #206a40; }

.result-icon { font-size: 3rem; margin-bottom: 0.8rem; }

.result-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; letter-spacing: 0.16em; text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.result-pos .result-label { color: #c07070; }
.result-neg .result-label { color: #70c090; }

.result-verdict {
    font-family: 'Instrument Serif', serif;
    font-size: 2.4rem; font-weight: 400; line-height: 1.2;
    margin-bottom: 0.7rem;
}
.result-pos .result-verdict { color: #f0c0c0; }
.result-neg .result-verdict { color: #c0f0d8; }

.result-desc {
    font-size: 0.88rem; color: #4a5a54; line-height: 1.7;
    max-width: 480px; margin: 0 auto 1.5rem auto;
}

/* prob ring */
.prob-wrap { display: flex; align-items: center; justify-content: center; gap: 1.2rem; margin-top: 1rem; }
.prob-bar-bg {
    width: 200px; height: 6px;
    background: #1a2020; border-radius: 99px; overflow: hidden;
}
.prob-fill-pos { height:100%; border-radius:99px; background:linear-gradient(90deg,#6a2020,#f0c0c0); }
.prob-fill-neg { height:100%; border-radius:99px; background:linear-gradient(90deg,#206a40,#c0f0d8); }
.prob-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1rem; min-width: 52px;
}
.result-pos .prob-num { color: #f0c0c0; }
.result-neg .prob-num { color: #c0f0d8; }
.prob-hint {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: #2a3a34; margin-top: 0.4rem;
}

/* ── Info strip ── */
.info-strip {
    display: flex; gap: 0.5rem; flex-wrap: wrap;
    justify-content: center; margin-top: 2rem;
}
.info-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 0.22rem 0.55rem; border-radius: 4px;
    background: #0d1419; color: #2a4a40; border: 1px solid #141e1e;
}

/* ── Disclaimer ── */
.disc {
    background: #0a0e0d; border: 1px solid #141e1e; border-radius: 10px;
    padding: 1rem 1.2rem; font-size: 0.78rem; color: #2e4040;
    line-height: 1.65; margin-top: 1.5rem; text-align: center;
}
.disc b { color: #3a5a50; }

/* ── Instructions ── */
.how-card {
    background: #0d1419; border: 1px solid #141e1e;
    border-radius: 12px; padding: 1.4rem 1.6rem; margin-bottom: 1.5rem;
}
.how-step {
    display: flex; align-items: flex-start; gap: 1rem; margin-bottom: 0.9rem;
}
.how-step:last-child { margin-bottom: 0; }
.how-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem; color: #3a8f7a;
    background: #0a1a14; border: 1px solid #1a3a2a;
    border-radius: 4px; padding: 0.15rem 0.45rem;
    min-width: 28px; text-align: center; margin-top: 0.1rem;
}
.how-text { font-size: 0.85rem; color: #4a5a54; line-height: 1.6; }
.how-text b { color: #7a9a90; }
</style>
""", unsafe_allow_html=True)


# ── Feature extraction (from your training script) ────────────────────────────
def extract_voice_features(file_path):
    try:
        snd = parselmouth.Sound(file_path)
        duration = snd.get_total_duration()
        pitch = call(snd, "To Pitch", 0.0, 75, 600)
        point_process = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        intensity = call(snd, "To Intensity", 75, 0.0, True)

        meanF0 = call(pitch, "Get mean", 0, 0, "Hertz")
        stdF0  = call(pitch, "Get standard deviation", 0, 0, "Hertz")
        minF0  = call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic")
        maxF0  = call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic")
        pitch_range = maxF0 - minF0

        jitter_local  = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer_local = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

        hnr     = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        meanHNR = call(hnr, "Get mean", 0, 0)

        mean_intensity = call(intensity, "Get mean", 0, 0, "energy")
        std_intensity  = call(intensity, "Get standard deviation", 0, 0)

        return {
            "meanF0": meanF0, "stdF0": stdF0, "pitch_range": pitch_range,
            "jitter_local": jitter_local, "shimmer_local": shimmer_local,
            "meanHNR": meanHNR, "mean_intensity": mean_intensity,
            "std_intensity": std_intensity, "duration": duration
        }
    except Exception as e:
        return None, str(e)


# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_PATH = "optimized_best_model.pkl"

@st.cache_resource(show_spinner=False)
def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

bundle      = None
model_ready = False

if os.path.exists(MODEL_PATH):
    try:
        bundle      = load_bundle(MODEL_PATH)
        model_ready = True
    except Exception as e:
        st.error(f"Model load error: {e}")

ALL_FEATURE_KEYS = [
    "meanF0", "stdF0", "pitch_range", "jitter_local", "shimmer_local",
    "meanHNR", "mean_intensity", "std_intensity", "duration"
]

DISPLAY_FEATURES = [
    ("meanF0",         "Mean F0"),
    ("stdF0",          "Std F0"),
    ("pitch_range",    "Pitch Range"),
    ("shimmer_local",  "Shimmer"),
    ("meanHNR",        "HNR"),
    ("mean_intensity", "Intensity"),
    ("std_intensity",  "Std Intensity"),
    ("duration",       "Duration"),
]


# ── Layout ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
    <span class="topbar-logo">⬡ VoiceScreen</span>
    <span class="topbar-tag">Parkinson's Detection · v2.0</span>
</div>
""", unsafe_allow_html=True)

badge = (
    '<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.65rem;'
    'letter-spacing:0.1em;text-transform:uppercase;color:#3a8f7a;">● Model Ready</span>'
    if model_ready else
    '<span style="font-family:\'JetBrains Mono\',monospace;font-size:0.65rem;'
    'letter-spacing:0.1em;text-transform:uppercase;color:#8f3a3a;">● Model Missing</span>'
)

st.markdown(f"""
<div class="hero">
    <div class="hero-label">AI-Powered Voice Analysis</div>
    <div class="hero-title">Detect Parkinson's<br>from your <em>Voice</em></div>
    <div class="hero-sub">
        Upload a short sustained vowel recording. The system extracts
        acoustic biomarkers automatically and analyses them with a
        trained stacking ensemble.
    </div>
    <div style="margin-top:1rem">{badge}</div>
</div>
""", unsafe_allow_html=True)

# How it works
st.markdown("""
<div class="how-card">
    <div class="how-step">
        <span class="how-num">01</span>
        <div class="how-text">
            <b>Record a voice sample</b> — sustain the vowel <b>"ahhh"</b> steadily
            for 3–5 seconds in a quiet environment.
        </div>
    </div>
    <div class="how-step">
        <span class="how-num">02</span>
        <div class="how-text">
            <b>Upload the .wav file</b> below. The app extracts 8 acoustic
            biomarkers automatically using Praat analysis.
        </div>
    </div>
    <div class="how-step">
        <span class="how-num">03</span>
        <div class="how-text">
            <b>Click Analyse</b> — the stacking ensemble (RF · SVM · AdaBoost → XGBoost)
            classifies the sample and shows the result with confidence.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Drop your .wav file here",
    type=["wav"],
    help="Sustained vowel recording, mono or stereo, any sample rate.",
    label_visibility="collapsed",
)

analyse_btn = st.button("🎙  Analyse Voice Recording", use_container_width=True,
                        disabled=uploaded_file is None)

if analyse_btn and uploaded_file is not None:
    with st.spinner("Extracting acoustic features…"):
        # Save upload to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        result = extract_voice_features(tmp_path)
        os.unlink(tmp_path)

    if result is None or isinstance(result, tuple):
        err = result[1] if isinstance(result, tuple) else "Unknown error"
        st.error(f"Feature extraction failed: {err}\n\nMake sure the file is a valid .wav recording.")
    else:
        features = result

        # Show extracted features
        feat_cells = "".join([
            f'<div class="feat-cell">'
            f'<div class="feat-name">{label}</div>'
            f'<div class="feat-val">{features[key]:.4f}</div>'
            f'</div>'
            for key, label in DISPLAY_FEATURES
        ])
        st.markdown(f'<div class="feat-grid">{feat_cells}</div>', unsafe_allow_html=True)

        # Run prediction
        if model_ready:
            try:
                input_df = pd.DataFrame(
                    [[features[k] for k in ALL_FEATURE_KEYS]],
                    columns=ALL_FEATURE_KEYS
                )

                mdl      = bundle["model"]
                scaler   = bundle["scaler"]
                imputer  = bundle["imputer"]
                selector = bundle.get("selector", None)

                X = imputer.transform(input_df)
                if selector is not None:
                    X = selector.transform(X)
                X = scaler.transform(X)

                pred     = int(mdl.predict(X)[0])
                prob_pos = float(mdl.predict_proba(X)[0][1]) if hasattr(mdl, "predict_proba") else (1.0 if pred == 1 else 0.0)

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.stop()
        else:
            # Demo mode
            pred     = 1 if (features["meanHNR"] < 22 and features["shimmer_local"] > 0.06) else 0
            prob_pos = 0.82 if pred == 1 else 0.19

        pct_pos = round(prob_pos * 100, 1)
        pct_neg = round(100 - pct_pos, 1)

        if pred == 1:
            st.markdown(f"""
            <div class="result-card result-pos">
                <div class="result-icon">⚠️</div>
                <div class="result-label">Detection Result</div>
                <div class="result-verdict">Parkinson's Risk Detected</div>
                <div class="result-desc">
                    Acoustic patterns in this voice recording are consistent with
                    Parkinson's disease. Please consult a neurologist for a full clinical evaluation.
                </div>
                <div class="prob-wrap">
                    <div>
                        <div class="prob-bar-bg">
                            <div class="prob-fill-pos" style="width:{pct_pos}%"></div>
                        </div>
                        <div class="prob-hint">Probability of Parkinson's</div>
                    </div>
                    <span class="prob-num">{pct_pos}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-neg">
                <div class="result-icon">✅</div>
                <div class="result-label">Detection Result</div>
                <div class="result-verdict">No Significant Indicators</div>
                <div class="result-desc">
                    The acoustic features of this recording do not show strong
                    Parkinson's-related patterns. Regular check-ups are still recommended.
                </div>
                <div class="prob-wrap">
                    <div>
                        <div class="prob-bar-bg">
                            <div class="prob-fill-neg" style="width:{pct_neg}%"></div>
                        </div>
                        <div class="prob-hint">Probability of Healthy</div>
                    </div>
                    <span class="prob-num">{pct_neg}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-strip">
            <span class="info-chip">Random Forest</span>
            <span class="info-chip">SVM rbf</span>
            <span class="info-chip">AdaBoost</span>
            <span class="info-chip">XGBoost meta</span>
            <span class="info-chip">Praat / Parselmouth</span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div class="disc">
    <b>⚠ Clinical Disclaimer</b><br>
    This tool is for <b>research and educational purposes only</b>.
    It is <b>not a substitute</b> for professional medical diagnosis.
    Always consult a qualified neurologist for clinical evaluation.
</div>
""", unsafe_allow_html=True)
