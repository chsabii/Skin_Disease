## 🏥 Skin Disease Classification System

An AI-powered skin disease classification system that leverages deep learning to provide fast, preliminary analysis of dermatological images. The core model uses **EfficientNetB0** with transfer learning to classify skin conditions into **8 merged clinical categories** (from an original, more granular set of classes), enabling practical and interpretable predictions in real-world scenarios.

**Created by: _Sohaib Nadeem_ – Data Scientist**

---

### 🌍 Motivation

Early detection of skin conditions can be life-saving, yet access to dermatologists is limited in many regions. This project aims to:

- **Improve accessibility**: Provide instant, preliminary AI-based analysis of skin images.
- **Support clinicians, not replace them**: Act as a decision-support tool to prioritize cases and guide further investigation.
- **Bridge the gap**: Help patients in under-served areas get faster insight before consulting a medical professional.

> ⚠️ **Medical Disclaimer**: This project is for **research and educational purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for any medical concerns.

---

### ✨ Key Features

- **Deep Learning Backbone**:  
  - **EfficientNetB0** used with transfer learning for robust feature extraction.  
  - Custom fully-connected classification head with batch normalization and dropout for better generalization.

- **Skin Disease Classes (Merged – 8 Classes)**:
  - **Acne**
  - **Bacterial_Infection**
  - **Benign_Tumors**
  - **Eczema**
  - **Fungal_Infection**
  - **Malignant**
  - **Normal**
  - **Psoriasis**

- **Production-Oriented Design**:
  - Reproducible model architecture via `create_model()`.
  - Consistent preprocessing pipeline using EfficientNet preprocessing.
  - Scriptable interface for integration into larger systems (APIs, web apps, etc.).

- **Command-Line Prediction Utilities**:
  - `predict_skin_disease.py` – one-shot prediction from an image path.
  - `test_prediction.py` – interactive CLI tester for quick experimentation.

---

### 🧠 Model Architecture

- **Backbone**: EfficientNetB0 (`imagenet` weights, `include_top=False`, global average pooling).
- **Input Resolution**: `224 x 224 x 3`.
- **Classification Head** (on top of EfficientNetB0 features):
  - Batch Normalization.
  - Dense(512, ReLU) → BatchNorm → Dropout(0.5).
  - Dense(256, ReLU) → BatchNorm → Dropout(0.4).
  - Dense(128, ReLU) → BatchNorm → Dropout(0.3).
  - Dense(8, Softmax) for final class probabilities.
- **Loss**: Categorical Cross-Entropy.  
- **Optimizer**: Adam (learning rate `5e-5`).

The full training workflow and experimentation are contained in the notebook:

- `Skin_Disease_Prediction_CNN_Model_Training.ipynb`

---

### 📁 Project Structure

```text
Skin_Disease/
├── best_model_merged.h5                      # Saved Keras model (merged classes)
├── weights_epoch_15.weights.h5              # Intermediate training weights
├── weights_epoch_40.weights.h5              # Final / best weights used for inference
├── predict_skin_disease.py                  # CLI script for single-image prediction
├── test_prediction.py                       # Interactive CLI tester
├── Skin_Disease_Prediction_CNN_Model_Training.ipynb  # Training & experimentation
├── PREDICTION_INSTRUCTIONS.md               # Detailed guide for prediction scripts
├── requirements.txt                         # Minimal dependencies for inference
└── README.md                                # Project documentation
```

---

### 🔧 Tech Stack

- **Deep Learning & ML**
  - **TensorFlow** / **Keras**
  - **EfficientNetB0** (transfer learning)
  - **NumPy**

- **Computer Vision & Image Handling**
  - **OpenCV**
  - **Pillow (PIL)**

- **Ecosystem & Deployment (Vision)**
  - Designed to be easily integrated with **FastAPI** for REST APIs.
  - Suitable for building an **interactive Streamlit web app** for real-time predictions.

---

### ✅ Setup & Installation

1. **Clone the repository**

```bash
git clone https://github.com/<your-username>/Skin_Disease.git
cd Skin_Disease/Skin_Disease
```

2. **Create and activate a virtual environment** (recommended)

```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux
```

3. **Install dependencies**

You can use the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

If you are setting up from scratch, make sure the following core packages are installed:

```bash
pip install tensorflow keras numpy opencv-python pillow
```

4. **Ensure model weights are available**

- Keep `weights_epoch_40.weights.h5` (and/or `best_model_merged.h5`) in the same directory as the prediction scripts.

---

### 🔍 Using the Prediction Scripts

You can use either the **command-line script** or the **interactive tester**. Both rely on the same underlying EfficientNetB0-based model.

#### 1. Command-Line Prediction (Recommended)

- **Script**: `predict_skin_disease.py`  
- **Usage**:

```bash
python predict_skin_disease.py path/to/your/test_image.jpg
```

This will:

- **Load** the EfficientNetB0-based model.
- **Load weights** from `weights_epoch_40.weights.h5`.
- **Preprocess** the input image (resize, normalize using EfficientNet preprocessing).
- **Output**:
  - Predicted class.
  - Confidence score.
  - Sorted probabilities for all 8 classes (with an ASCII bar visualization).

#### 2. Interactive CLI Tester

- **Script**: `test_prediction.py`  
- **Usage**:

```bash
python test_prediction.py
```

You will be prompted to enter an image path, and the script will display:

- Predicted class name.
- Confidence percentage.
- Full probability distribution across all classes.

For more details, see `PREDICTION_INSTRUCTIONS.md`.

---

### 🧩 Integrating into Your Own Code

The main prediction utilities are exposed via reusable functions in `predict_skin_disease.py`:

- **`create_model()`** – builds the EfficientNetB0-based model architecture.
- **`preprocess_image(image_path)`** – applies all necessary preprocessing to a raw image file.
- **`predict_image(model, image_path)`** – runs inference and returns:
  - Per-class probabilities.
  - Predicted class index.
  - Predicted class name.
  - Confidence score.

A minimal integration example:

```python
from predict_skin_disease import create_model, preprocess_image, predict_image

# Create and load model
model = create_model()
model.load_weights("weights_epoch_40.weights.h5")

# Run prediction
predictions, idx, class_name, confidence = predict_image(
    model,
    "path/to/image.jpg",
)

print(f"Predicted class: {class_name} ({confidence * 100:.2f}%)")
```

This structure makes it straightforward to:

- Wrap the model inside a **FastAPI** endpoint for RESTful inference.
- Create a **Streamlit** dashboard for interactive, browser-based predictions.

---

### 📓 Training Notebook

The complete training workflow, including:

- Data loading and preprocessing.
- Class merging strategy.
- Model creation and compilation.
- Training loops, callbacks, and checkpoints.
- Evaluation and metrics tracking.

is available in the notebook:

- `Skin_Disease_Prediction_CNN_Model_Training.ipynb`

You can open it in Jupyter Notebook, JupyterLab, or VS Code to explore or extend the training process.

---

### 🚀 Roadmap & Future Work

- **FastAPI REST API** for serving predictions in production environments.
- **Streamlit web interface** for real-time, user-friendly experimentation.
- **Extended class coverage** beyond merged 8 classes, targeting the original 22+ fine-grained conditions.
- **Explainability**: Grad-CAM / saliency map visualizations to highlight important regions in skin images.
- **Robust evaluation** on diverse, real-world datasets.

---

### 👤 Author

- **Name**: Sohaib Nadeem  
- **Role**: Data Scientist  
- **Focus**: Applied Machine Learning & Computer Vision for Healthcare Accessibility

If you use this work, find it helpful, or build on top of it, starring the repository and mentioning **"Skin Disease Classification System by Sohaib Nadeem"** is highly appreciated.

---

### 📜 License

Specify your license of choice here (for example, MIT, Apache 2.0, or a custom research-only license).  
Until a formal license is added, please treat this repository as **all rights reserved** and contact the author before using it commercially.


