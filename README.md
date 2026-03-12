# 🧠 Parkinson's Disease Detection via Voice

A clinical-grade AI web application that detects Parkinson's disease from voice recordings using acoustic biomarker analysis. Built with Streamlit and powered by a Stacking Ensemble model (Random Forest · SVM · AdaBoost → XGBoost).

---

## 📌 Overview

Parkinson's disease affects vocal characteristics in measurable ways — changes in pitch stability, harmonics, and amplitude variation can be detected from a sustained vowel recording. This app automates the full pipeline: from raw audio to clinical prediction, in seconds.

The model was trained on real clinical voice recordings from Parkinson's patients and healthy controls, with data augmentation applied to improve generalization.

---

## ⚠️ Audio Quality Requirement — Read Before Using

> **Prediction accuracy is directly dependent on the quality of the audio recording.**

This model was trained on **studio-quality, clinically recorded voice samples** captured in controlled acoustic environments with professional microphones. As a result:

- Recordings made on **phone microphones** in everyday environments may produce **inaccurate predictions**
- Background noise, room echo, and automatic phone audio processing (compression, noise suppression) artificially distort jitter, shimmer, and HNR values — the core features the model relies on
- A noisy or poor-quality recording of a **healthy person may incorrectly show Parkinson's risk** due to inflated acoustic perturbation values

**For reliable results, recordings must meet the following standards:**

| Requirement | Specification |
|---|---|
| Microphone | Studio condenser mic or clinical-grade USB microphone |
| Environment | Soundproof or acoustically treated room — zero background noise |
| Format | `.wav`, mono, 44.1kHz or higher sample rate |
| Content | Sustained vowel **"ahhh"** held steadily for **3–5 seconds** |
| Distance | Microphone placed **5–10 cm** from mouth |
| Breath | No breath sounds, clicks, or pauses within the sustained vowel |

**This app is not designed for casual phone recordings.** If you are using it for research or clinical screening, ensure recordings are captured under the conditions described above.

---

## 🎯 Features

- 🎙 **Audio file upload** — drop a `.wav` file directly into the app
- ⚙️ **Automatic feature extraction** — 8 acoustic biomarkers extracted using Praat via Parselmouth
- 🤖 **Stacking Ensemble prediction** — Random Forest + SVM + AdaBoost stacked with XGBoost as meta-learner
- 📊 **Confidence score** — prediction probability displayed with a visual bar
- 🔬 **Feature inspection** — extracted biomarker values shown before prediction

---

## 🧬 Acoustic Biomarkers Extracted

| Feature | Description |
|---|---|
| `meanF0` | Mean vocal fundamental frequency (Hz) |
| `stdF0` | Standard deviation of fundamental frequency |
| `pitch_range` | Max F0 − Min F0 (Hz) |
| `shimmer_local` | Amplitude perturbation between cycles |
| `meanHNR` | Harmonics-to-noise ratio (dB) |
| `mean_intensity` | Mean vocal intensity (energy) |
| `std_intensity` | Standard deviation of vocal intensity |
| `duration` | Total recording duration (seconds) |

> Note: `jitter_local` is extracted but automatically removed by the model's `VarianceThreshold` preprocessing step as it carries no predictive signal in this dataset.

---

## 🏗️ Model Architecture

```
Input Audio (.wav)
       ↓
Praat Feature Extraction (Parselmouth)
       ↓
SimpleImputer → VarianceThreshold → StandardScaler
       ↓
┌─────────────────────────────────┐
│  Base Learners (cross-val)      │
│  ├── Random Forest (tuned)      │
│  ├── SVM (RBF kernel)           │
│  └── AdaBoost                   │
└────────────┬────────────────────┘
             ↓
       XGBoost (meta-learner)
             ↓
      Final Prediction
```

---

## 📁 Project Structure

```
parkinsons_audio_app/
│
├── app.py                      ← Streamlit web application
├── optimized_best_model.pkl    ← Trained stacking ensemble bundle
├── requirements.txt            ← Python dependencies
└── README.md                   ← This file
```

---

## 💻 Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/Anandbala10/parkinsons-voice-detection-app.git
cd parkinsons-voice-detection-app
```

**2. Create a virtual environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run app.py
```

The app will automatically open in your browser. If it doesn't, manually navigate to **http://localhost:8501** — this link only works on your local device while the app is running.

---

## ☁️ Deploy on Streamlit Cloud

1. Fork or push this repository to your GitHub account
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
3. Click **New app** → select this repository → set main file to `app.py`
4. Click **Deploy**

---

## ⚠️ Clinical Disclaimer

This application is intended for **research and educational purposes only**. It is **not a certified medical device** and must **not be used as a substitute** for professional neurological diagnosis. Predictions made by this system should not be used to make clinical decisions without evaluation by a qualified neurologist.

The accuracy of predictions is highly dependent on audio recording quality. Recordings that do not meet the studio-quality standards described above may produce unreliable results.

---

## 🛠️ Built With

- [Streamlit](https://streamlit.io) — Web application framework
- [Parselmouth](https://parselmouth.readthedocs.io) — Python interface for Praat acoustic analysis
- [scikit-learn](https://scikit-learn.org) — Machine learning pipeline
- [XGBoost](https://xgboost.readthedocs.io) — Gradient boosting meta-learner
- [NumPy](https://numpy.org) / [Pandas](https://pandas.pydata.org) — Data processing
