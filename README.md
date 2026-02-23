# ✍️ Handwriting Recognition System

An offline desktop application that recognizes handwritten letters and
digits using deep learning. Users draw characters on a canvas, and the
AI predicts the result in real time.

## ✅ Supported Characters

-   A--Z
-   a--z
-   0--9\
    Total Classes: 62

------------------------------------------------------------------------

## 📌 Project Overview

This project consists of two main components:

### 1️⃣ Training Module

-   Trained using Google Colab (Free GPU)
-   Dataset: EMNIST (Extended MNIST)
-   800,000+ handwritten character images
-   62 output classes
-   50 training epochs

### 2️⃣ Desktop Application

-   280×280 drawing canvas
-   Brush size: 8 pixels
-   Works completely offline
-   Real-time character prediction

------------------------------------------------------------------------

## 🧠 Model Architecture

-   Input: 28×28 grayscale image
-   3 Convolutional Layers (32 → 64 → 128 filters)
-   Batch Normalization
-   Dropout (reduces overfitting)
-   Fully Connected Layers: 256 → 128
-   Output Layer: 62 neurons

Total Parameters: 477,726\
Trainable Parameters: 476,318

------------------------------------------------------------------------

## 🔄 Processing Pipeline

1.  User draws on canvas
2.  Convert image to grayscale
3.  Segment individual characters
4.  Preprocess each character:
    -   Flip colors
    -   Add padding to make square
    -   Resize to 28×28
    -   Normalize to 0--1
5.  Model predicts 62 probabilities
6.  Highest probability selected as final character

------------------------------------------------------------------------

## 📊 Performance

-   Test Accuracy: 88.12%
-   Test Loss: 0.3167
-   Training Time: 1--2 hours (Colab GPU)

### Common Confusions

-   0 and O
-   1, l, and I
-   5 and S

------------------------------------------------------------------------

## ⚙️ Technologies Used

-   Python
-   TensorFlow / Keras
-   Google Colab
-   EMNIST Dataset

------------------------------------------------------------------------

## 🚀 Future Improvements

-   Improve accuracy above 90%
-   Improve segmentation for multiple characters
-   Add confidence score display
-   Deploy as web or mobile app

------------------------------------------------------------------------

## 📎 Conclusion

This project demonstrates a complete deep learning pipeline --- from
EMNIST dataset preprocessing to building a real-time offline handwriting
recognition desktop application.
