import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import shutil
from datetime import datetime

# Configuration
SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 5
INPUT_SHAPE = (128, 128, 3)

# Class names
CLASS_NAMES = [
    "Ageratum conyzoidis",
    "Amaranthus spinosus", 
    "Echinochloa colona",
    "Echinochloa crus-galli",
    "Parthenium hysterophorus"
]

def create_model(input_shape, num_classes):
    """Create the CNN model architecture"""
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def prepare_data_generators(data_dir, img_size, batch_size):
    """Prepare data generators with augmentation"""
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # Using 20% of data for validation
    )

    # Only rescaling for validation and test data
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        seed=SEED
    )

    # Validation generator
    val_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        seed=SEED
    )
    
    return train_generator, val_generator

def train_model():
    # Set random seeds for reproducibility
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    
    # Check for GPU availability
    print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Prepare data generators
    print("Preparing data generators...")
    train_gen, val_gen = prepare_data_generators(
        data_dir='dataset',  # Update this path to your dataset directory
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    # Create and compile model
    print("Creating model...")
    model = create_model(INPUT_SHAPE, NUM_CLASSES)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    checkpoint_cb = callbacks.ModelCheckpoint(
        'trainedModels/best_seed_model_improved.keras',
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )
    
    early_stopping_cb = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # TensorBoard callback
    log_dir = "logs/fit/" + datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_cb = callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    # Train the model
    print("Starting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr, tensorboard_cb],
        verbose=1
    )
    
    # Save the final model
    final_model_path = 'trainedModels/final_seed_model_improved.keras'
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    # Plot training history
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """Plot training and validation accuracy/loss"""
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

if __name__ == "__main__":
    # Create a backup of existing models if they exist
    if os.path.exists('best_seed_model_improved.keras'):
        backup_name = f'best_seed_model_improved_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.keras'
        shutil.copy2('best_seed_model_improved.keras', backup_name)
        print(f"Created backup of existing model: {backup_name}")
    
    if os.path.exists('final_seed_model_improved.keras'):
        backup_name = f'final_seed_model_improved_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.keras'
        shutil.copy2('final_seed_model_improved.keras', backup_name)
        print(f"Created backup of existing model: {backup_name}")
    
    # Start training
    model, history = train_model()
    
    print("Training completed successfully!")
    print("Model saved to 'models/' directory")