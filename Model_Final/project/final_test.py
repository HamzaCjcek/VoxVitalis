import os
import site
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import librosa
import onnxruntime as ort
from faster_whisper import WhisperModel

# =============================================================================
# CONFIGURATION
# =============================================================================
TEST_AUDIO_PATH = r"C:\Users\hello\Downloads\LuControl\F54.mp3"
MODEL_PATH = "alzheimer_model.onnx"
COLUMNS_PATH = "model_columns.pkl"

# Feature dictionaries
SEARCH_TERMS = {
    "fillers": ["um", "uh", "er", "ah", "like", "you know", "hmm"],
    "empty_words": ["thing", "stuff", "something", "that", "it"],
    "target_words": ["cookie", "jar", "stool", "sink", "water", "overflow", "curtain", "boy", "girl", "woman"]
}

warnings.filterwarnings("ignore")


# =============================================================================
# ENVIRONMENT SETUP (GPU DLL FIX)
# =============================================================================
def fix_gpu_paths():
    """Adds NVIDIA CUDA/cuDNN paths to environment for Windows users."""
    try:
        paths = site.getsitepackages()
        for p in paths:
            nvidia_path = os.path.join(p, 'nvidia')
            if os.path.exists(nvidia_path):
                for component in ['cublas', 'cudnn']:
                    bin_path = os.path.join(nvidia_path, component, 'bin')
                    if os.path.exists(bin_path):
                        os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]
    except Exception as e:
        print(f"Warning: GPU path setup failed: {e}")


fix_gpu_paths()

# =============================================================================
# MODEL LOADING
# =============================================================================
print("Initializing models...")

# 1. Initialize Whisper (ASR)
try:
    # Attempt to use GPU (Device Index 1 as requested)
    whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16", device_index=1)
    print("✓ Whisper initialized on GPU.")
except Exception as e:
    print(f"⚠ GPU Init Failed: {e}. Falling back to CPU.")
    whisper_model = WhisperModel("large-v3", device="cpu", compute_type="int8")

# 2. Initialize ONNX (Classifier)
if not os.path.exists(MODEL_PATH) or not os.path.exists(COLUMNS_PATH):
    raise FileNotFoundError("Critical files (model or columns) are missing.")

try:
    # Load Feature Columns
    model_columns = joblib.load(COLUMNS_PATH)

    # Load ONNX Session
    # providers=['CUDAExecutionProvider', 'CPUExecutionProvider'] checks GPU first, then CPU
    ort_sess = ort.InferenceSession(MODEL_PATH, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print(f"✓ ONNX model loaded from {MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"Failed to load ONNX model: {e}")


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================
def extract_features(audio_path):
    features = {}
    try:
        # --- A. Text Analysis (Whisper) ---
        segments, _ = whisper_model.transcribe(audio_path, beam_size=1, language="en", vad_filter=True)
        text_segments = [s.text for s in segments]
        full_text = " ".join(text_segments).lower()
        words = full_text.split()
        word_count = len(words)

        features["Kelime_Sayisi"] = word_count
        features["TTR_Orani"] = len(set(words)) / word_count if word_count > 0 else 0

        for category, keywords in SEARCH_TERMS.items():
            # Count category total
            features[f"Total_{category}"] = sum([full_text.count(k) for k in keywords])
            # Count individual words (in case model uses them)
            for k in keywords:
                clean_key = k.replace(" ", "_")
                features[f"Kelime_{clean_key}"] = full_text.count(k)

        # --- B. Audio Analysis (Librosa) ---
        y, sr = librosa.load(audio_path, sr=None)

        # Silence/Speech Duration
        intervals = librosa.effects.split(y, top_db=25)
        speech_duration = sum([end - start for start, end in intervals]) / sr
        total_duration = librosa.get_duration(y=y, sr=sr)

        features["Sure_Toplam"] = total_duration
        features["Sure_Konusma"] = speech_duration
        features["Oran_Sessizlik"] = (total_duration - speech_duration) / total_duration if total_duration > 0 else 0
        features["Duraksama_Sayisi"] = len(intervals) - 1 if len(intervals) > 0 else 0
        features["Konusma_Hizi"] = word_count / speech_duration if speech_duration > 0 else 0

        # Pitch (Fundamental Frequency)
        f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        f0 = f0[~np.isnan(f0)]
        if len(f0) > 0:
            features["Pitch_Mean"] = np.mean(f0)
            features["Pitch_Std"] = np.std(f0)
        else:
            features["Pitch_Mean"] = 0
            features["Pitch_Std"] = 0

        # MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i, val in enumerate(np.mean(mfcc, axis=1)):
            features[f"MFCC_Mean_{i + 1}"] = val
        for i, val in enumerate(np.std(mfcc, axis=1)):
            features[f"MFCC_Std_{i + 1}"] = val

        # RMS Energy
        features["RMS_Mean"] = np.mean(librosa.feature.rms(y=y))

        return features

    except Exception as e:
        print(f"Error during analysis: {e}")
        return None


# =============================================================================
# MAIN INFERENCE PIPELINE
# =============================================================================
if __name__ == "__main__":
    print(f"\nProcessing audio: {os.path.basename(TEST_AUDIO_PATH)}")

    # 1. Extract raw features
    raw_data = extract_features(TEST_AUDIO_PATH)

    if raw_data:
        # 2. Align features with model expectations
        # This fills missing features with 0 and drops extra features
        df = pd.DataFrame([raw_data])
        df = df.reindex(columns=model_columns, fill_value=0)

        # 3. Prepare Input for ONNX (Must be float32)
        input_tensor = df.to_numpy(dtype=np.float32)

        # 4. Get ONNX Node Names
        input_name = ort_sess.get_inputs()[0].name
        label_name = ort_sess.get_outputs()[0].name  # Predicted Class
        prob_name = ort_sess.get_outputs()[1].name  # Probability Map

        # 5. Run Inference
        results = ort_sess.run([label_name, prob_name], {input_name: input_tensor})

        prediction = results[0][0]  # 0 or 1
        probabilities = results[1][0]  # {0: 0.2, 1: 0.8}

        # Calculate percentages
        prob_alzheimer = probabilities.get(1, 0) * 100
        prob_healthy = probabilities.get(0, 0) * 100

        # 6. Report Results
        print("\n" + "=" * 40)
        print(" DIAGNOSTIC REPORT")
        print("=" * 40)

        if prediction == 1:
            print(f"🔴 RESULT: SIGNS OF ALZHEIMER DETECTED")
            print(f"📊 Confidence: {prob_alzheimer:.2f}%")
        else:
            print(f"🟢 RESULT: HEALTHY / CONTROL")
            print(f"📊 Confidence: {prob_healthy:.2f}%")

        print("-" * 40)
        print("Metrics:")
        print(f"   • Word Count: {raw_data.get('Kelime_Sayisi', 0)}")
        print(f"   • Pauses:     {raw_data.get('Duraksama_Sayisi', 0)}")
        print("=" * 40 + "\n")

    else:
        print("Analysis failed.")