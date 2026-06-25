import tensorflow as tf
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dropout, Flatten, Dense,
    BatchNormalization, Activation
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import LearningRateScheduler

# --- 1. CONFIGURATION PARAMETERS ---
BATCH_SIZE = 128
# Using 30 epochs is a good balance for this advanced model on the standard MNIST dataset
TOTAL_EPOCHS = 30
NUM_CLASSES = 10
INPUT_SHAPE = (28, 28, 1)

# Learning Rate Scheduler Parameters
INITIAL_LR = 1e-3
MIN_LR = 1e-5
WARMUP_EPOCHS = 5

# --- 2. DYNAMIC LEARNING RATE SCHEDULER (LRS) ---
def lr_schedule(epoch):
    """
    Implements Linear Warmup followed by Cosine Annealing Decay.
    """
    if epoch < WARMUP_EPOCHS:
        # Linear Warmup Phase: Increases LR from a small value to INITIAL_LR
        rate = INITIAL_LR * (epoch + 1) / WARMUP_EPOCHS
    else:
        # Cosine Decay Phase: Decreases LR from INITIAL_LR to MIN_LR
        current_epoch = epoch - WARMUP_EPOCHS
        total_decay_epochs = TOTAL_EPOCHS - WARMUP_EPOCHS
        cosine_decay = 0.5 * (1 + np.cos(np.pi * current_epoch / total_decay_epochs))
        rate = MIN_LR + (INITIAL_LR - MIN_LR) * cosine_decay
    
    return rate

# Initialize the callback
lr_callback = LearningRateScheduler(lr_schedule, verbose=1)

# --- 3. DATA PREPARATION ---
# Load the standard MNIST dataset
(x_train, y_train), (x_val, y_val) = mnist.load_data()

# Reshape data to have a single channel and normalize pixel values
x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype('float32') / 255.0
x_val = x_val.reshape(x_val.shape[0], 28, 28, 1).astype('float32') / 255.0

# One-Hot Encode the labels
y_train = to_categorical(y_train, NUM_CLASSES)
y_val = to_categorical(y_val, NUM_CLASSES)

print(f"Training data shape: {x_train.shape}")
print(f"Validation data shape: {x_val.shape}")

# --- 4. DATA AUGMENTATION SETUP ---
# Define the generator to create variations of training images
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
# Fit the generator on the training data
datagen.fit(x_train)

# --- 5. ADVANCED V-CNN MODEL DEFINITION ---
# This architecture uses Batch Normalization before the ReLU activation
model = Sequential()

# Block 1: Double Convolution (32 filters)
model.add(Conv2D(32, (3, 3), input_shape=INPUT_SHAPE, use_bias=False))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(32, (3, 3), use_bias=False))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Block 2: Double Convolution (64 filters)
model.add(Conv2D(64, (3, 3), use_bias=False))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (3, 3), use_bias=False))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Classification Head
model.add(Flatten())
model.add(Dense(128, use_bias=False))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(NUM_CLASSES, activation='softmax'))

model.summary()

# --- 6. COMPILATION AND TRAINING ---
# Use the Adam optimizer with the initial learning rate
optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR)

model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model using the augmented data generator
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
    epochs=TOTAL_EPOCHS,
    verbose=1,
    validation_data=(x_val, y_val),
    callbacks=[lr_callback] # Apply the learning rate scheduler
)

# --- 7. EVALUATION AND SAVING ---
score = model.evaluate(x_val, y_val, verbose=0)
print(f"\nValidation Loss: {score[0]:.4f}")
print(f"Validation Accuracy: {score[1] * 100:.2f}%")

model.save("advanced_mnist_recognizer.keras")
print("\nModel saved as advanced_mnist_recognizer.keras")