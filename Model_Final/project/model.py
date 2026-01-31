import os
import sys
import joblib
import warnings
import site
import librosa
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from faster_whisper import WhisperModel
from docx import Document

# =============================================================================
# ⚙️ USER CONFIGURATION
# =============================================================================

# MODES:
# "TRAIN" -> Reads all folders, trains the model, and saves it. (Slow)
# "TEST" -> Loads the saved model and predicts the 'TEST_FILE'. (Fast)
MODE = "TRAIN"

# FILE TO TEST (Only used in "TEST" mode):
TEST_FILE = r"C:\Users\hello\Desktop\Test_Sesim.wav"

# TRAINING DIRECTORIES (Only used in "TRAIN" mode):
# Format: { "Folder_Path": Label } (1 = Dementia, 0 = Control)
DATASET_FOLDERS = {
    # DEMENTIA (1)
    r"C:\Users\hello\Desktop\Demetia\Pitt\Dementiacookie": 1,
    r"C:\Users\hello\Desktop\Demetia\Pitt\Dementiafluency": 1,
    r"C:\Users\hello\Desktop\Demetia\Pitt\Dementiarecall": 1,
    r"C:\Users\hello\Desktop\Demetia\Pitt\Dementiasentece": 1,
    # CONTROL (0)
    r"C:\Users\hello\Desktop\Demetia\Pitt\PittControlcookie": 0,
    r"C:\Users\hello\Desktop\Demetia\Pitt\PittControlfluency": 0,
    r"C:\Users\hello\Desktop\Demetia\Pitt\PittControlrecall": 0,
    r"C:\Users\hello\Desktop\Demetia\Pitt\PittControlsentence": 0,
}

# OUTPUT FILES
MODEL_FILENAME = "alzheimer_model.pkl"
COLUMNS_FILENAME = "model_columns.pkl"
LOG_FILENAME = "Rapor_Alzheimer_Analiz.docx"

# =============================================================================
# 0. SYSTEM SETUP
# =============================================================================
warnings.filterwarnings("ignore")


def log_message(message):
    """Logs messages toconsole and a Word document."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    full_msg = f"[{timestamp}] {message}"
    print(full_msg)

    try:
        doc = Document(LOG_FILENAME) if os.path.exists(LOG_FILENAME) else Document()
        doc.add_paragraph(full_msg)
        doc.save(LOG_FILENAME)
    except Exception as e:
        print(f"⚠️ Log Error: {e}")


# Fix for NVIDIA/Windows DLL issues
try:
    paths = site.getsitepackages()
    for p in paths:
        nvidia_path = os.path.join(p, 'nvidia')
        if os.path.exists(nvidia_path):
            for component in ['cublas', 'cudnn']:
                bin_path = os.path.join(nvidia_path, component, 'bin')
                if os.path.exists(bin_path):
                    os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]
except Exception:
    pass

# Initialize Whisper
log_message("🧠 Initializing Whisper Model (Large-v3)...")
try:
    # Try GPU first
    whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16", device_index=0)
    log_message("✅ Whisper running on GPU.")
except Exception as e:
    log_message(f"⚠️ GPU Failed ({e}). Switching to CPU...")
    whisper_model = WhisperModel("large-v3", device="cpu", compute_type="int8")

# =============================================================================
# 1. FEATURE EXTRACTION ENGINE
# =============================================================================
SEARCH_TERMS = {
    "fillers": ["um", "uh", "er", "ah", "like", "you know", "hmm"],
    "empty_words": ["thing", "stuff", "something", "that", "it"],
    "target_words": ["cookie", "jar", "stool", "sink", "water", "overflow", "curtain", "boy", "girl", "woman"]
}


def extract_features(file_path):
    """
    Extracts both linguistic (text) and acoustic (sound) features from an audio file.
    """
    features = {}
    try:
        # --- A. LINGUISTIC ANALYSIS (Whisper) ---
        segments, _ = whisper_model.transcribe(file_path, beam_size=1, language="en", vad_filter=True)
        text_segments = [s.text for s in segments]
        full_text = " ".join(text_segments).lower()
        words = full_text.split()
        word_count = len(words)

        features["Kelime_Sayisi"] = word_count

        # TTR (Type-Token Ratio) - Vocabulary Richness
        unique_words = set(words)
        features["TTR_Orani"] = len(unique_words) / word_count if word_count > 0 else 0

        # Keyword Counting
        for category, keywords in SEARCH_TERMS.items():
            total_count = sum([full_text.count(k) for k in keywords])
            features[f"Total_{category}"] = total_count

        # --- B. ACOUSTIC ANALYSIS (Librosa) ---
        y, sr = librosa.load(file_path, sr=None)

        # Silence & Pauses
        intervals = librosa.effects.split(y, top_db=25)
        speech_duration = sum([end - start for start, end in intervals]) / sr
        total_duration = librosa.get_duration(y=y, sr=sr)

        features["Sure_Toplam"] = total_duration
        features["Sure_Konusma"] = speech_duration
        features["Oran_Sessizlik"] = (total_duration - speech_duration) / total_duration if total_duration > 0 else 0
        features["Duraksama_Sayisi"] = len(intervals) - 1 if len(intervals) > 0 else 0
        features["Konusma_Hizi"] = word_count / speech_duration if speech_duration > 0 else 0

        # Pitch (F0) - Analysis of Monotony
        f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        f0 = f0[~np.isnan(f0)]
        if len(f0) > 0:
            features["Pitch_Mean"] = np.mean(f0)
            features["Pitch_Std"] = np.std(f0)  # Low std deviation = Monotonous voice
        else:
            features["Pitch_Mean"] = 0
            features["Pitch_Std"] = 0

        # MFCC (Voice Texture)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i, val in enumerate(np.mean(mfcc, axis=1)):
            features[f"MFCC_Mean_{i + 1}"] = val
        for i, val in enumerate(np.std(mfcc, axis=1)):
            features[f"MFCC_Std_{i + 1}"] = val

        # Energy (RMS)
        features["RMS_Mean"] = np.mean(librosa.feature.rms(y=y))

        return features

    except Exception as e:
        log_message(f"❌ Analysis Error ({os.path.basename(file_path)}): {e}")
        return None


# =============================================================================
# 2. MAIN EXECUTION FLOW
# =============================================================================

if __name__ == "__main__":

    # --- MODE: TRAIN ---
    if MODE == "TRAIN":
        log_message("🚀 MODE: TRAINING STARTED...")
        all_data = []

        # Iterate through folders
        for folder, label in DATASET_FOLDERS.items():
            if not os.path.exists(folder):
                log_message(f"⚠️ Folder not found: {folder}")
                continue

            files = [os.path.join(folder, f) for f in os.listdir(folder) if
                     f.lower().endswith(('.mp3', '.wav', '.m4a'))]
            log_message(f"📂 Scanning {os.path.basename(folder)} ({len(files)} files)...")

            for i, file_path in enumerate(files):
                print(f"   Processing: {i + 1}/{len(files)}", end="\r")
                data = extract_features(file_path)
                if data:
                    data["Etiket"] = label
                    all_data.append(data)

        if all_data:
            # Create DataFrame
            df = pd.DataFrame(all_data).fillna(0)

            # Split Data
            X = df.drop(columns=["Etiket"])
            y = df["Etiket"]

            # Train Model
            log_message("🤖 Training Random Forest...")
            clf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10)
            clf.fit(X, y)

            # SAVE MODEL & COLUMNS
            joblib.dump(clf, MODEL_FILENAME)
            joblib.dump(X.columns.tolist(), COLUMNS_FILENAME)

            log_message("✅ TRAINING COMPLETE.")
            log_message(f"💾 Model saved to: {MODEL_FILENAME}")
            log_message(f"💾 Columns saved to: {COLUMNS_FILENAME}")

            # Quick accuracy check
            preds = clf.predict(X)
            acc = accuracy_score(y, preds)
            log_message(f"🏆 Training Set Accuracy: {acc * 100:.2f}%")

        else:
            log_message("❌ No data found! Please check your folder paths.")

    # --- MODE: TEST ---
    elif MODE == "TEST":
        log_message("🔍 MODE: SINGLE FILE TEST")

        # Validation
        if not os.path.exists(MODEL_FILENAME):
            log_message(f"❌ Error: Model file '{MODEL_FILENAME}' not found. Run in 'TRAIN' mode first.")
            sys.exit()

        if not os.path.exists(TEST_FILE):
            log_message(f"❌ Error: Test file not found -> {TEST_FILE}")
            sys.exit()

        # Load Resources
        log_message("📂 Loading model...")
        clf = joblib.load(MODEL_FILENAME)
        train_columns = joblib.load(COLUMNS_FILENAME)

        # Analyze
        log_message(f"🎤 Analyzing: {os.path.basename(TEST_FILE)}")
        new_data = extract_features(TEST_FILE)

        if new_data:
            # Align features with training data
            df_new = pd.DataFrame([new_data])
            df_new = df_new.reindex(columns=train_columns, fill_value=0)

            # Predict
            prediction = clf.predict(df_new)[0]
            probability = clf.predict_proba(df_new)[0]  # [Healthy_Prob, Sick_Prob]

            # Report
            print("\n" + "=" * 50)
            print("🩺 DIAGNOSTIC REPORT")
            print("=" * 50)

            if prediction == 1:
                print(f"🚨 RESULT: SIGNS OF ALZHEIMER DETECTED")
                print(f"📊 Confidence: {probability[1] * 100:.2f}%")
            else:
                print(f"✅ RESULT: HEALTHY / CONTROL")
                print(f"📊 Confidence: {probability[0] * 100:.2f}%")

            print("-" * 30)
            print("💡 Key Biomarkers:")
            print(f"   - Word Count: {new_data.get('Kelime_Sayisi', 0)}")
            print(f"   - Pauses: {new_data.get('Duraksama_Sayisi', 0)}")
            print(f"   - TTR (Vocabulary Richness): {new_data.get('TTR_Orani', 0):.2f}")
            print(f"   - Pitch Variability (Monotony): {new_data.get('Pitch_Std', 0):.2f}")
            print("=" * 50 + "\n")

        else:
            log_message("❌ Failed to analyze the file.")