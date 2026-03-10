# Skin Disease Model Prediction Guide

This guide explains how to use your trained model (`weights_epoch_40.weights.h5`) to make predictions on test images.

## Prerequisites

Make sure you have the required packages installed:

```bash
pip install tensorflow keras numpy opencv-python pillow
```

## Model Information

- **Model Architecture**: EfficientNetB0 with custom classification head
- **Input Size**: 224x224 pixels
- **Number of Classes**: 8 merged classes
- **Classes**: 
  1. Acne
  2. Bacterial_Infection
  3. Benign_Tumors
  4. Eczema
  5. Fungal_Infection
  6. Malignant
  7. Normal
  8. Psoriasis

## Usage Methods

### Method 1: Command Line Script (Recommended)

Use `predict_skin_disease.py` for command-line predictions:

```bash
python predict_skin_disease.py path/to/your/test_image.jpg
```

**Example:**
```bash
python predict_skin_disease.py test_image.jpg
```

This will:
- Load the model architecture
- Load weights from `weights_epoch_40.weights.h5`
- Preprocess the image
- Make a prediction
- Display results with confidence scores for all classes

### Method 2: Interactive Script

Use `test_prediction.py` for interactive testing:

```bash
python test_prediction.py
```

The script will:
1. Load the model
2. Prompt you to enter the image path
3. Display prediction results

## Output Format

Both scripts will display:
- **Predicted Class**: The most likely skin disease class
- **Confidence**: Probability score (0-100%)
- **All Class Probabilities**: Confidence scores for all 8 classes, sorted by probability

Example output:
```
============================================================
SKIN DISEASE PREDICTION RESULTS
============================================================
Image: test_image.jpg

Predicted Class: Eczema
Confidence: 87.45%

------------------------------------------------------------
All Class Probabilities:
------------------------------------------------------------
Eczema                   :  87.45% ████████████████████████████████████████ ←
Psoriasis                :   8.23% ████
Acne                     :   2.15% █
Normal                   :   1.05%
Bacterial_Infection      :   0.67%
Benign_Tumors            :   0.32%
Fungal_Infection         :   0.10%
Malignant                :   0.03%
============================================================
```

## Supported Image Formats

The scripts support common image formats:
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`

## Troubleshooting

### Error: "Weights file not found"
- Make sure `weights_epoch_40.weights.h5` is in the same directory as the script
- Check the file name is exactly `weights_epoch_40.weights.h5`

### Error: "Could not read image"
- Check the image path is correct
- Verify the image file exists
- Ensure the image format is supported

### Error: "Cannot import tensorflow"
- Install TensorFlow: `pip install tensorflow`
- If using GPU, install: `pip install tensorflow-gpu`

## Notes

- The model expects images to be preprocessed using EfficientNet preprocessing
- Images are automatically resized to 224x224 pixels
- The model outputs probabilities for all 8 classes (they sum to 1.0)
- The highest probability class is the predicted class

## Example Usage in Python Code

If you want to use the model in your own code:

```python
from predict_skin_disease import create_model, preprocess_image, predict_image

# Load model
model = create_model()
model.load_weights("weights_epoch_40.weights.h5")

# Make prediction
predictions, pred_class, class_name, confidence = predict_image(
    model, 
    "path/to/image.jpg"
)

print(f"Predicted: {class_name} ({confidence*100:.2f}%)")
```

