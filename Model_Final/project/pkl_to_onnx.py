import os
import joblib
import numpy as np
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

# Configuration
MODEL_PATH = "eski/alzheimer_final_model.pkl"
COLUMNS_PATH = "model_columns.pkl"
ONNX_OUTPUT_PATH = "alzheimer_model.onnx"

# 1. File Validation
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not os.path.exists(COLUMNS_PATH):
    raise FileNotFoundError(f"Columns file not found: {COLUMNS_PATH}")

# 2. Load Model and Columns
print("Loading model...")
clf = joblib.load(MODEL_PATH)
columns = joblib.load(COLUMNS_PATH)
n_features = len(columns)

print(f"Model loaded. Feature count: {n_features}")

# 3. Create Dummy Input
# Required for ONNX tracing. Shape: [1, n_features], dtype: float32
dummy_input = np.random.randn(1, n_features).astype(np.float32)

# 4. Convert to ONNX
print("Starting ONNX conversion...")
initial_type = [('float_input', FloatTensorType([None, n_features]))]

try:
    onx = to_onnx(clf, dummy_input, initial_types=initial_type)

    # 5. Save Output
    with open(ONNX_OUTPUT_PATH, "wb") as f:
        f.write(onx.SerializeToString())

    print(f"Success. ONNX file saved to: {ONNX_OUTPUT_PATH}")

except Exception as e:
    print(f"Conversion failed: {e}")