# FER-model

## This was Course Project of CS-663 

A Facial Expression Recognition (FER) model.

## Authors

- Aryan Mahajan (23B1077)
- Priyanshu Kumar (23B0970)

## Repository

```
git clone https://github.com/Priyanshu-511/FER-model.git
```

## Overview

This project implements a facial expression recognition model that detects and classifies human emotions from facial images using a deep Convolutional Neural Network (CNN) trained on grayscale 48x48 face images.

## Model Architecture

The model is a 4-block CNN built with TensorFlow/Keras:

- **Block 1:** 2x Conv2D (64 filters) + BatchNorm + ReLU, MaxPooling, Dropout (0.25)
- **Block 2:** 2x Conv2D (128 filters) + BatchNorm + ReLU, MaxPooling, Dropout (0.3)
- **Block 3:** 2x Conv2D (256 filters) + BatchNorm + ReLU, MaxPooling, Dropout (0.4)
- **Block 4:** Conv2D (512 filters) + BatchNorm + ReLU, Flatten, Dropout (0.5)
- **Dense layers:** 512 → 256 units with BatchNorm, ReLU, and Dropout (0.5)
- **Output:** Softmax layer over the emotion classes

## Dataset

- Input images are 48x48 grayscale
- Expected folder structure (one subfolder per emotion class):
  ```
  datasets/
  ├── angry/
  ├── happy/
  ├── sad/
  ├── surprise/
  ├── neutral/
  └── ...
  ```
- Preprocessing: grayscale conversion, resize to 48x48, histogram equalization, pixel normalization (0-1)
- Class imbalance is handled via oversampling minority classes to the median class size
- Data is split into train / validation / test sets (with stratification)

## Training Details

- **Optimizer:** Adam (learning rate 0.0001)
- **Loss:** Categorical cross-entropy
- **Batch size:** 64
- **Epochs:** Up to 200 (with early stopping)
- **Data augmentation:** rotation, width/height shift, zoom, horizontal flip
- **Callbacks:**
  - `EarlyStopping` (patience 30, monitors val_accuracy)
  - `ReduceLROnPlateau` (patience 10, factor 0.5)
  - `ModelCheckpoint` (saves best model by val_accuracy)

Training produces:
- `emotion_recognition_model.keras` — the trained model
- `emotion_labels.npy` — the emotion class labels
- `confusion_matrix_results.png` — confusion matrix on the test set
- `training_progress.png` — accuracy/loss curves

## Getting Started

1. Clone the repository
   ```
   git clone https://github.com/Priyanshu-511/FER-model.git
   cd FER-model
   ```
2. Install dependencies
   ```
   pip install -r requirements.txt
   ```
3. Update `DATA_PATH` in the training script to point to your dataset directory
4. Train the model
   ```
   python train.py
   ```

## Predicting on New Images

After training, use the `predict_emotion()` function to classify a new face image:

```python
predict_emotion('path/to/your_image.jpg')
```

This prints the predicted emotion, confidence score, and per-class probability breakdown, and displays the image alongside a confidence bar chart.

## Requirements

- Python 3.x
- tensorflow
- opencv-python
- numpy
- scikit-learn
- matplotlib
- seaborn

## License

This project is for academic purposes.
