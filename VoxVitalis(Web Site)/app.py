import os
import site
import joblib
import pandas as pd
import librosa
import librosa.display
import numpy as np
import onnxruntime as ort
from faster_whisper import WhisperModel
import tempfile
from flask import Flask, render_template, request, jsonify

# =============================================================================
# ⚙️ SETTINGS AND CONSTANTS
# =============================================================================
MODEL_FOLDER = os.path.join(os.getcwd(), 'models')
MODEL_ONNX_PATH = os.path.join(MODEL_FOLDER, "alzheimer_model.onnx")
COLUMNS_PKL_PATH = os.path.join(MODEL_FOLDER, "model_columns.pkl")

# Word lists for feature extraction
WORD_LISTS = {
    "Fillers": ["um", "uh", "er", "ah", "like", "you know", "hmm"],
    "Empty": ["thing", "stuff", "something", "that", "it"],
    "Target": ["cookie", "jar", "stool", "sink", "water", "overflow", "curtain", "boy", "girl", "woman"]
}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Global variables for models
model_whisper = None
session_onnx = None
model_columns = None
device_used = "Unknown"


# =============================================================================
# 0. GPU AND MODEL LOADING
# =============================================================================
def gpu_fix():
    """Fixes Windows GPU DLL paths."""
    try:
        paths = site.getsitepackages()
        for p in paths:
            nvidia_path = os.path.join(p, 'nvidia')
            if os.path.exists(nvidia_path):
                for alt in ['cublas', 'cudnn']:
                    bin_path = os.path.join(nvidia_path, alt, 'bin')
                    if os.path.exists(bin_path):
                        os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]
    except:
        pass


def load_models():
    """Loads the models."""
    global model_whisper, session_onnx, model_columns, device_used

    print("🧠 Loading Models...")
    gpu_fix()

    # 1. Whisper Model
    try:
        # Using CPU directly to avoid recent GPU DLL errors (cublas64_12.dll not found).
        # If CUDA installation is fixed, this can be reverted to device="cuda".
        model_whisper = WhisperModel("large-v3", device="cpu", compute_type="int8")
        device_used = "CPU"
    except Exception as e:
        print(f"Whisper initialization error: {e}")
        # Fallback to CPU
        model_whisper = WhisperModel("large-v3", device="cpu", compute_type="int8")
        device_used = "CPU"

    # 2. ONNX Model
    try:
        if os.path.exists(MODEL_ONNX_PATH) and os.path.exists(COLUMNS_PKL_PATH):
            # ONNX Inference Session (CPU only for stability)
            session_onnx = ort.InferenceSession(MODEL_ONNX_PATH, providers=['CPUExecutionProvider'])
            model_columns = joblib.load(COLUMNS_PKL_PATH)
            print("✅ ONNX Model Loaded.")
        else:
            print(f"⚠️ WARNING: Model files not found: {MODEL_ONNX_PATH}")
            session_onnx = None
            model_columns = None
    except Exception as e:
        print(f"❌ Model loading error: {e}")
        session_onnx = None
        model_columns = None


# Load on startup
load_models()


# =============================================================================
# 1. ANALYSIS LOGIC
# =============================================================================
def get_benchmarks(age, gender):
    """
    Returns approximate healthy benchmark values based on age and gender.
    These are PLACEHOLDER values for demonstration purposes.
    """
    # Base values
    benchmarks = {
        "speech_speed": 2.5,  # words/sec
        "pause_count": 5,  # count
        "ttr": 0.55,  # ratio
        "pitch_std": 40.0  # Hz
    }

    # Simple adjustments based on Age
    # Older adults might speak slightly slower with more pauses
    age = int(age)
    if age > 60:
        benchmarks["speech_speed"] -= 0.2
        benchmarks["pause_count"] += 2
        benchmarks["pitch_std"] -= 5.0

    # Simple adjustments based on Gender
    # Women generally have higher pitch variability than men
    if gender.lower() == "female":
        benchmarks["pitch_std"] += 15.0

    return benchmarks


def analyze_audio_logic(file_path):
    features = {}

    # --- WHISPER ---
    if model_whisper:
        segments, info = model_whisper.transcribe(file_path, beam_size=1, language="en", vad_filter=True)
        text_segments = [s.text for s in segments]
        text = " ".join(text_segments).lower()
    else:
        text = ""

    words = text.split()
    total_words = len(words)

    features["Kelime_Sayisi"] = total_words
    features["TTR_Orani"] = len(set(words)) / total_words if total_words > 0 else 0

    detailed_word_counts = {}

    for category, w_list in WORD_LISTS.items():
        total_count = sum([text.count(k) for k in w_list])
        # Mapping category names for compatibility with the model's expected feature names
        # 'Fillers' -> 'total_dolgu', 'Empty' -> 'total_boş' (Turkish in model features)
        cat_key = category.lower()
        if category == "Fillers":
            cat_key = "dolgu"
        elif category == "Empty":
            cat_key = "boş"
        elif category == "Target":
            cat_key = "hedef"

        features[f"Total_{cat_key}"] = total_count

        detailed_word_counts[category] = {k: text.count(k) for k in w_list}

        for k in w_list:
            k_clean = k.replace(" ", "_")
            features[f"Kelime_{k_clean}"] = text.count(k)

    # --- LIBROSA ---
    y, sr = librosa.load(file_path, sr=None)
    intervals = librosa.effects.split(y, top_db=25)
    speech_duration = sum([end - start for start, end in intervals]) / sr
    total_duration = librosa.get_duration(y=y, sr=sr)

    features["Sure_Toplam"] = total_duration
    features["Sure_Konusma"] = speech_duration
    features["Oran_Sessizlik"] = (total_duration - speech_duration) / total_duration if total_duration > 0 else 0
    features["Duraksama_Sayisi"] = len(intervals) - 1 if len(intervals) > 0 else 0
    features["Konusma_Hizi"] = total_words / speech_duration if speech_duration > 0 else 0

    # Pitch
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    f0 = f0[~np.isnan(f0)]

    if len(f0) > 0:
        features["Pitch_Mean"] = float(np.mean(f0))
        features["Pitch_Std"] = float(np.std(f0))
    else:
        features["Pitch_Mean"] = 0.0
        features["Pitch_Std"] = 0.0

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for i, val in enumerate(np.mean(mfcc, axis=1)): features[f"MFCC_Mean_{i + 1}"] = float(val)
    for i, val in enumerate(np.std(mfcc, axis=1)): features[f"MFCC_Std_{i + 1}"] = float(val)

    features["RMS_Mean"] = float(np.mean(librosa.feature.rms(y=y)))

    # Convert MFCC to list for JSON serialization
    mfcc_list = mfcc.tolist()

    return features, text, detailed_word_counts, mfcc_list


# =============================================================================
# 2. FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/recommendations')
def recommendations():
    return render_template('recommendations.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'audio_file' not in request.files:
        return jsonify({'error': 'File not found'}), 400

    file = request.files['audio_file']
    age = request.form.get('age', 65)
    gender = request.form.get('gender', 'female')

    if file.filename == '':
        return jsonify({'error': 'File not selected'}), 400

    if not (session_onnx and model_columns):
        return jsonify({'error': 'Model files are not loaded on the server!'}), 503

    try:

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
            file.save(temp.name)
            temp_path = temp.name

        # Run analysis
        feats, transcript, word_stats, mfcc_data = analyze_audio_logic(temp_path)

        # Create DataFrame
        df = pd.DataFrame([feats])
        df = df.reindex(columns=model_columns, fill_value=0)

        # Prediction
        input_data = df.to_numpy(dtype=np.float32)
        input_name = session_onnx.get_inputs()[0].name

        # ONNX Run
        label_name = session_onnx.get_outputs()[0].name
        prob_name = session_onnx.get_outputs()[1].name
        result = session_onnx.run([label_name, prob_name], {input_name: input_data})

        prediction = int(result[0][0])
        probabilities = result[1][0]

        prob_sick = float(probabilities.get(1, 0))
        prob_healthy = float(probabilities.get(0, 0))

        # Get benchmarks
        benchmarks = get_benchmarks(age, gender)

        # JSON Response
        response = {
            'success': True,
            'prediction': prediction,
            'prob_sick': prob_sick,
            'prob_healthy': prob_healthy,
            'transcript': transcript,
            'features': feats,
            'word_stats': word_stats,
            'benchmarks': benchmarks
            # 'mfcc': mfcc_data # Data might be too large, enable if needed
        }

        # Cleanup
        os.remove(temp_path)

        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        error_msg = str(e)
        if "Format not recognised" in error_msg:
            return jsonify({
                               'error': 'Audio format not supported. Please upload a standard WAV or MP3 file, or use the Record feature.'}), 400
        return jsonify({'error': f"Processing Error: {error_msg}"}), 500


if __name__ == '__main__':
    # Suppress HuggingFace Hub symlink warning on Windows
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    # Debug mode active
    app.run(debug=True, port=5000)