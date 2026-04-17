# CIFAR-10 Deep CNN Classification

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10-green)
![Status](https://img.shields.io/badge/Status-Completed-success)

A deep learning project that performs **image classification on the CIFAR-10 dataset** using a custom-built **Deep Convolutional Neural Network (CNN)** in **PyTorch**. This repository demonstrates the full workflow of a computer vision project, from data preprocessing and model training to evaluation and visualization.

---

## Overview

This project implements a custom **Deep CNN** architecture to classify images into the 10 categories of the CIFAR-10 dataset.  
It is designed as a clean and educational deep learning project that shows:

- image preprocessing and augmentation
- CNN model design using PyTorch
- training and evaluation pipeline
- performance visualization
- confusion matrix and classification report
- sample predictions on test images

---

## Dataset

The project uses the **CIFAR-10** dataset, a standard benchmark dataset in computer vision.

### Classes
- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

### Dataset Usage in This Project
For quicker experimentation, a subset of the dataset is used:

- **Training samples:** 5,000
- **Test samples:** 1,000
- **Image size after preprocessing:** 64 × 64

---

## Model Architecture

The model is a custom **Deep Convolutional Neural Network** with:

- 4 convolutional blocks
- ReLU activation
- Batch Normalization
- Max Pooling
- Fully connected layers
- Dropout regularization

### Architecture Summary

- **Input:** 3 × 64 × 64
- **Block 1:** Conv(3 → 32) → ReLU → BatchNorm → Conv(32 → 32) → ReLU → BatchNorm → MaxPool
- **Block 2:** Conv(32 → 64) → ReLU → BatchNorm → Conv(64 → 64) → ReLU → BatchNorm → MaxPool
- **Block 3:** Conv(64 → 128) → ReLU → BatchNorm → Conv(128 → 128) → ReLU → BatchNorm → MaxPool
- **Block 4:** Conv(128 → 256) → ReLU → BatchNorm → Conv(256 → 256) → ReLU → BatchNorm → MaxPool
- **Classifier:** Flatten → Linear(256×4×4 → 512) → Dropout → Linear(512 → 128) → Dropout → Linear(128 → 10)

---

## Features

- Custom Deep CNN implementation in PyTorch
- Automatic device selection (**CPU/GPU**)
- CIFAR-10 preprocessing and normalization
- Data augmentation using horizontal flip
- Training loss visualization
- Test accuracy visualization
- Sample prediction display
- Confusion matrix generation
- Classification report with precision, recall, and F1-score

---

## Technologies Used

- **Python**
- **PyTorch**
- **Torchvision**
- **NumPy**
- **Matplotlib**
- **Scikit-learn**

---

## Project Structure

```bash
cifar10-deepcnn-classification/
│
├── cifar10_deepcnn.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/cifar10-deepcnn-classification.git
cd cifar10-deepcnn-classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**On Windows**
```bash
venv\Scripts\activate
```

**On macOS/Linux**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

Create a `requirements.txt` file with the following:

```txt
torch
torchvision
matplotlib
numpy
scikit-learn
```

---

## How to Run

```bash
python cifar10_deepcnn.py
```

---

## Output

After running the script, the project produces:

- device information
- dataset summary
- model architecture printout
- training loss
- training accuracy
- test accuracy
- loss curve
- accuracy curve
- sample predictions
- confusion matrix
- classification report

---

## Results

This project is currently configured as a **quick demonstration**, using:

- a subset of the CIFAR-10 dataset
- only **1 training epoch**
- CPU or GPU depending on availability

Because of this setup, the model achieves **moderate accuracy**, but it successfully demonstrates that the network is learning and extracting useful image features.

### Performance can be improved by:
- increasing the number of epochs
- using the full CIFAR-10 dataset
- training on GPU
- tuning hyperparameters
- adding more augmentation techniques

---

## Future Improvements

Possible improvements for this project include:

- training on the full CIFAR-10 dataset
- increasing training epochs
- adding validation split
- saving model checkpoints
- applying learning rate scheduling
- comparing multiple CNN architectures
- deploying the trained model in a web app

---

## Learning Outcomes

This project demonstrates practical understanding of:

- Convolutional Neural Networks (CNNs)
- image preprocessing and augmentation
- PyTorch model building
- model training and optimization
- classification evaluation metrics
- deep learning result visualization

---

## GitHub Topics

Add these topics to your repository for better visibility:

`pytorch` `cnn` `cifar10` `deep-learning` `computer-vision` `image-classification` `python` `machine-learning` `neural-network` `batch-normalization`

---

## Author

Fahim Muntasir Tuhin
Student | Developer | Deep Learning Enthusiast

---

## License

This project is open-source and intended for **academic, educational, and learning purposes**.
