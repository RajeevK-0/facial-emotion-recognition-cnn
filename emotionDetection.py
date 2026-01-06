import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
import matplotlib.pyplot as plt
import os

# --- CONFIGURATION ---
# Path to your dataset folder (relative or absolute path)
DATASET_PATH = 'dataset' 

# Image Dimensions (Standard for emotion detection is often 48x48)
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 64  # Process 64 images at a time
EPOCHS = 25      # Number of times to show the model the entire dataset

# --- 1. DATA PIPELINE (ENGINEERING) ---
print("Loading data from local directories...")

# Create an ImageGenerator that rescales and splits data
datagen = ImageDataGenerator(
    rescale=1./255,        # Normalize pixel values (0-255 -> 0-1)
    validation_split=0.2   # Use 20% of data for validation (testing)
)

# Load Training Data (80%)
train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    color_mode="grayscale", # Convert to grayscale to match typical emotion models
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Load Validation Data (20%)
validation_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode='categorical',
    subset='validation'
)

# Check if classes were found
print(f"Classes found: {train_generator.class_indices}")

# --- 2. MODEL ARCHITECTURE (CNN) ---
model = Sequential([
    # Input Layer + Block 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    MaxPooling2D(2, 2),
    
    # Block 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Block 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Classification Head
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5), # Drops 50% of neurons during training to prevent overfitting
    Dense(5, activation='softmax') # Output layer: 5 neurons for 5 emotions
])

# Compile the model
model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

model.summary()

# --- 3. TRAINING LOOP ---
print("Starting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    epochs=EPOCHS
)

# --- 4. SAVE THE MODEL ---
model.save('emotion_model.h5')
print("Model saved as 'emotion_model.h5'")

# --- 5. VISUALIZATION (OPTIONAL BUT GOOD FOR RESUME) ---
# Plot accuracy
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim([0, 1])
plt.legend(loc='lower right')
plt.savefig('training_results.png') # Save chart as image
print("Training chart saved as 'training_results.png'")