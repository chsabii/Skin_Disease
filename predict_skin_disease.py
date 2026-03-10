"""
Skin Disease Prediction Script
Loads the trained model and makes predictions on test images
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.optimizers import Adam
import cv2
from PIL import Image
import os
import sys

# Model parameters (must match training configuration)
IMG_SIZE = 224
NUM_CLASSES = 8

# Merged class names (8 classes)
MERGED_CLASSES = [
    'Acne',
    'Bacterial_Infection',
    'Benign_Tumors',
    'Eczema',
    'Fungal_Infection',
    'Malignant',
    'Normal',
    'Psoriasis'
]


def create_model():
    """Create the model architecture (must match training)"""
    # Load pre-trained EfficientNetB0 model
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )

    # Freeze base model layers
    base_model.trainable = False

    # Create model architecture using Functional API
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)

    # Add batch normalization
    x = layers.BatchNormalization()(x)

    # First dense block
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)

    # Second dense block
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    # Third dense block
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    # Output layer
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = keras.Model(inputs, outputs)

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.00005, beta_1=0.9, beta_2=0.999),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def preprocess_image(image_path):
    """
    Preprocess image for prediction
    Args:
        image_path: Path to the image file
    Returns:
        Preprocessed image array ready for model input
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Convert to array and add batch dimension
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply EfficientNet preprocessing
    img_array = preprocess_input(img_array)
    
    return img_array


def predict_image(model, image_path):
    """
    Make prediction on a single image
    Args:
        model: Loaded Keras model
        image_path: Path to the image file
    Returns:
        predictions: Array of probabilities for each class
        predicted_class: Index of predicted class
        class_name: Name of predicted class
    """
    # Preprocess image
    img = preprocess_image(image_path)
    
    # Make prediction
    predictions = model.predict(img, verbose=0)
    
    # Get predicted class
    predicted_class = np.argmax(predictions[0])
    class_name = MERGED_CLASSES[predicted_class]
    confidence = predictions[0][predicted_class]
    
    return predictions[0], predicted_class, class_name, confidence


def display_results(image_path, predictions, predicted_class, class_name, confidence):
    """
    Display prediction results
    """
    print("\n" + "="*60)
    print("SKIN DISEASE PREDICTION RESULTS")
    print("="*60)
    print(f"Image: {image_path}")
    print(f"\nPredicted Class: {class_name}")
    print(f"Confidence: {confidence*100:.2f}%")
    print("\n" + "-"*60)
    print("All Class Probabilities:")
    print("-"*60)
    
    # Sort predictions by probability
    sorted_indices = np.argsort(predictions)[::-1]
    
    for idx in sorted_indices:
        prob = predictions[idx]
        bar_length = int(prob * 40)
        bar = "█" * bar_length
        marker = "←" if idx == predicted_class else " "
        print(f"{MERGED_CLASSES[idx]:25s}: {prob*100:6.2f}% {bar} {marker}")
    
    print("="*60 + "\n")


def main():
    """Main function"""
    # Check if image path is provided
    if len(sys.argv) < 2:
        print("Usage: python predict_skin_disease.py <image_path>")
        print("\nExample:")
        print("  python predict_skin_disease.py test_image.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    
    # Check if weights file exists
    weights_path = "weights_epoch_40.weights.h5"
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found: {weights_path}")
        print("Please make sure weights_epoch_40.weights.h5 is in the current directory.")
        sys.exit(1)
    
    print("Loading model...")
    # Create model
    model = create_model()
    
    # Load weights
    print(f"Loading weights from {weights_path}...")
    try:
        model.load_weights(weights_path)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"Error loading weights: {e}")
        sys.exit(1)
    
    # Make prediction
    print(f"\nMaking prediction on: {image_path}")
    try:
        predictions, predicted_class, class_name, confidence = predict_image(model, image_path)
        
        # Display results
        display_results(image_path, predictions, predicted_class, class_name, confidence)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

