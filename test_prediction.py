"""
Simple interactive script to test model predictions
Run this script and it will prompt for an image path
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.optimizers import Adam
import cv2
import os

# Model parameters
IMG_SIZE = 224
NUM_CLASSES = 8

# Class names
CLASSES = [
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
    """Create model architecture"""
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.00005),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def load_and_preprocess(image_path):
    """Load and preprocess image"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


# Main execution
if __name__ == "__main__":
    print("="*60)
    print("Skin Disease Prediction - Model Testing")
    print("="*60)
    
    # Load model
    print("\n1. Creating model architecture...")
    model = create_model()
    
    # Load weights
    weights_file = "weights_epoch_40.weights.h5"
    if not os.path.exists(weights_file):
        print(f"\n❌ Error: {weights_file} not found!")
        print("Please make sure the weights file is in the current directory.")
        exit(1)
    
    print(f"2. Loading weights from {weights_file}...")
    model.load_weights(weights_file)
    print("✅ Model loaded successfully!")
    
    # Get image path
    print("\n" + "="*60)
    image_path = input("Enter the path to your test image: ").strip()
    
    # Remove quotes if present
    image_path = image_path.strip('"').strip("'")
    
    if not os.path.exists(image_path):
        print(f"\n❌ Error: Image not found at: {image_path}")
        exit(1)
    
    # Make prediction
    print(f"\n3. Processing image: {image_path}")
    try:
        img = load_and_preprocess(image_path)
        predictions = model.predict(img, verbose=0)
        
        # Get results
        predicted_idx = np.argmax(predictions[0])
        predicted_class = CLASSES[predicted_idx]
        confidence = predictions[0][predicted_idx]
        
        # Display results
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        print(f"Predicted Class: {predicted_class}")
        print(f"Confidence: {confidence*100:.2f}%")
        print("\nAll Probabilities:")
        print("-"*60)
        
        sorted_idx = np.argsort(predictions[0])[::-1]
        for idx in sorted_idx:
            prob = predictions[0][idx]
            marker = " ← PREDICTED" if idx == predicted_idx else ""
            print(f"  {CLASSES[idx]:25s}: {prob*100:6.2f}%{marker}")
        
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()

