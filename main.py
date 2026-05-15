import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense,
                                      Dropout, BatchNormalization, Activation)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# My configuration
IMAGE_HEIGHT = 48
IMAGE_WIDTH = 48
DATA_PATH = "/content/drive/MyDrive/Colab Notebooks/datasets/"
TRAINING_BATCH = 64
NUM_EPOCHS = 200

def load_emotion_data(directory):
    """Load and preprocess facial emotion images"""
    all_images = []
    all_labels = []
    
    print("Starting data loading process...")
    
    for emotion_folder in os.listdir(directory):
        emotion_path = os.path.join(directory, emotion_folder)
        
        if not os.path.isdir(emotion_path):
            continue
        
        loaded_count = 0
        for image_file in os.listdir(emotion_path):
            file_path = os.path.join(emotion_path, image_file)
            
            try:
                # Read as grayscale for emotion detection
                image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                
                if image is not None:
                    # Resize to standard dimensions
                    image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))
                    
                    # Apply histogram equalization for better contrast
                    image = cv2.equalizeHist(image)
                    
                    # Scale pixel values to 0-1 range
                    image = image.astype('float32') / 255.0
                    
                    all_images.append(image)
                    all_labels.append(emotion_folder)
                    loaded_count += 1
                    
            except Exception as error:
                print(f"Failed to load {file_path}: {error}")
        
        print(f"Successfully loaded {loaded_count} images from '{emotion_folder}' folder")
    
    # Convert to numpy arrays and add channel dimension
    all_images = np.array(all_images, dtype=np.float32)
    all_images = np.expand_dims(all_images, axis=-1)
    all_labels = np.array(all_labels)
    
    print(f"\nTotal images in dataset: {all_images.shape[0]}")
    return all_images, all_labels

def balance_classes(X_data, y_data, encoded_labels):
    """Balance the dataset by oversampling minority classes"""
    unique_labels = np.unique(encoded_labels)
    
    # Calculate median samples per class as target
    class_sizes = [np.sum(encoded_labels == label) for label in unique_labels]
    target_size = int(np.median(class_sizes))
    
    balanced_X = []
    balanced_y = []
    
    for label in unique_labels:
        # Get all samples for this class
        indices = np.where(encoded_labels == label)[0]
        class_X = X_data[indices]
        class_y = y_data[indices]
        
        # If we need more samples, randomly duplicate some
        if len(indices) < target_size:
            extra_needed = target_size - len(indices)
            extra_indices = np.random.choice(len(class_X), extra_needed, replace=True)
            class_X = np.concatenate([class_X, class_X[extra_indices]])
            class_y = np.concatenate([class_y, class_y[extra_indices]])
        
        balanced_X.append(class_X)
        balanced_y.append(class_y)
    
    # Combine all classes
    balanced_X = np.concatenate(balanced_X)
    balanced_y = np.concatenate(balanced_y)
    
    # Shuffle the data
    random_order = np.random.permutation(len(balanced_X))
    return balanced_X[random_order], balanced_y[random_order]

def create_emotion_model(input_dimensions, output_classes):
    """Build a CNN architecture for emotion recognition"""
    model = Sequential()
    
    # First convolutional block
    model.add(Conv2D(64, (3, 3), padding='same', input_shape=input_dimensions))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Conv2D(64, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    # Second convolutional block
    model.add(Conv2D(128, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Conv2D(128, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.3))
    
    # Third convolutional block
    model.add(Conv2D(256, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Conv2D(256, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.4))
    
    # Fourth convolutional block
    model.add(Conv2D(512, (3, 3), padding='same'))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Flatten())
    model.add(Dropout(0.5))
    
    # Fully connected layers
    model.add(Dense(512))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    
    model.add(Dense(256))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    
    # Output layer
    model.add(Dense(output_classes, activation='softmax'))
    
    return model

# Load the dataset
images, labels = load_emotion_data(DATA_PATH)

# Encode labels to numbers
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

print("\nClass distribution in dataset:")
for emotion_class in label_encoder.classes_:
    count = np.sum(labels == emotion_class)
    percentage = (count / len(labels)) * 100
    print(f"{emotion_class}: {count} samples ({percentage:.1f}%)")

# Balance the dataset
print("\nBalancing dataset...")
images_balanced, labels_balanced = balance_classes(images, labels, encoded_labels)
encoded_labels_balanced = label_encoder.transform(labels_balanced)
labels_categorical = to_categorical(encoded_labels_balanced)
total_classes = len(label_encoder.classes_)

print(f"Balanced dataset size: {images_balanced.shape[0]} images")

# Split into train, validation, and test sets
X_temp, X_test, y_temp, y_test = train_test_split(
    images_balanced, labels_categorical,
    test_size=0.15, random_state=42, stratify=encoded_labels_balanced
)

y_temp_classes = np.argmax(y_temp, axis=1)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.176, random_state=42, stratify=y_temp_classes
)

print(f"\nData split:")
print(f"Training samples: {X_train.shape[0]}")
print(f"Validation samples: {X_val.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# Setup data augmentation for training
augmentation = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Build and compile the model
my_model = create_emotion_model((IMAGE_HEIGHT, IMAGE_WIDTH, 1), total_classes)

my_model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

my_model.summary()

# Setup training callbacks
stop_early = EarlyStopping(
    monitor='val_accuracy',
    patience=30,
    restore_best_weights=True,
    verbose=1,
    mode='max'
)

adjust_learning_rate = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.5,
    patience=10,
    min_lr=1e-7,
    verbose=1,
    mode='max'
)

save_best = ModelCheckpoint(
    'best_model_checkpoint.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Train the model
print("\nStarting training...")
training_history = my_model.fit(
    augmentation.flow(X_train, y_train, batch_size=TRAINING_BATCH),
    steps_per_epoch=len(X_train) // TRAINING_BATCH,
    epochs=NUM_EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[stop_early, adjust_learning_rate, save_best],
    verbose=1
)

# Load best model and evaluate
from tensorflow.keras.models import load_model

try:
    my_model = load_model('best_model_checkpoint.keras')
    print("\nLoaded best performing model")
except:
    print("\nUsing final model")

# Evaluate performance
train_loss, train_accuracy = my_model.evaluate(X_train[:1000], y_train[:1000], verbose=0)
val_loss, val_accuracy = my_model.evaluate(X_val, y_val, verbose=0)
test_loss, test_accuracy = my_model.evaluate(X_test, y_test, verbose=0)

print(f"\n{'='*50}")
print(f"Model Performance Results:")
print(f"{'='*50}")
print(f"Training Accuracy: {train_accuracy*100:.2f}%")
print(f"Validation Accuracy: {val_accuracy*100:.2f}%")
print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"{'='*50}")

# Generate predictions for analysis
predictions = my_model.predict(X_test, verbose=0)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = np.argmax(y_test, axis=1)

# Show detailed classification report
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("\nDetailed Performance by Emotion:")
print(classification_report(
    true_classes,
    predicted_classes,
    target_names=label_encoder.classes_,
    digits=3
))

# Create confusion matrix visualization
conf_matrix = confusion_matrix(true_classes, predicted_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - Emotion Predictions')
plt.ylabel('Actual Emotion')
plt.xlabel('Predicted Emotion')
plt.tight_layout()
plt.savefig('confusion_matrix_results.png', dpi=150)
plt.show()

# Plot training progress
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(training_history.history['accuracy'], label='Training')
plt.plot(training_history.history['val_accuracy'], label='Validation')
plt.axhline(y=test_accuracy, color='red', linestyle='--', label=f'Test: {test_accuracy*100:.1f}%')
plt.title('Model Accuracy Over Time')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(training_history.history['loss'], label='Training')
plt.plot(training_history.history['val_loss'], label='Validation')
plt.title('Model Loss Over Time')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_progress.png', dpi=150)
plt.show()

# Function to predict emotion from new images
def predict_emotion(image_path, display=True):
    """Predict emotion from a facial image"""
    
    # Load and preprocess the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")
    
    original_img = img.copy()
    
    # Apply same preprocessing as training
    img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))
    img = cv2.equalizeHist(img)
    img = img.astype('float32') / 255.0
    img_array = np.expand_dims(np.expand_dims(img, axis=-1), axis=0)
    
    # Make prediction
    prediction = my_model.predict(img_array, verbose=0)[0]
    predicted_class = np.argmax(prediction)
    confidence_score = np.max(prediction)
    emotion_name = label_encoder.inverse_transform([predicted_class])[0]
    
    # Display results
    print(f"\nPrediction for: {os.path.basename(image_path)}")
    print(f"Detected Emotion: {emotion_name.upper()}")
    print(f"Confidence: {confidence_score*100:.2f}%")
    print("\nAll predictions:")
    
    for i, emotion in enumerate(label_encoder.classes_):
        bar = '█' * int(prediction[i] * 50)
        print(f"{emotion}: {prediction[i]*100:5.2f}% {bar}")
    
    if display:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.imshow(original_img, cmap='gray')
        ax1.set_title('Input Image')
        ax1.axis('off')
        
        ax2.barh(label_encoder.classes_, prediction * 100)
        ax2.set_xlabel('Confidence (%)')
        ax2.set_title(f'Prediction: {emotion_name.upper()} ({confidence_score*100:.1f}%)')
        ax2.set_xlim([0, 100])
        
        plt.tight_layout()
        plt.show()
    
    return emotion_name, confidence_score

# Save the trained model
print("\nSaving model...")
my_model.save('emotion_recognition_model.keras')
np.save('emotion_labels.npy', label_encoder.classes_)
print("Model saved successfully!")

print(f"\nTraining Complete!")
print(f"Final Test Accuracy: {test_accuracy*100:.2f}%")
print("Use predict_emotion('your_image.jpg') to test on new images")