
# CityPulse AI
### Deep Learning-Based Urban Sound Event Classification

## Overview
CityPulse AI is a deep learning application that
classifies environmental audio into 10 sound categories
using a CNN trained on UrbanSound8K.

## Technology Stack
- Python
- PyTorch
- Librosa
- FastAPI
- PostgreSQL
- SQLAlchemy
- HTML, CSS, JavaScript
- Streamlit (if used in the project)

## Dataset
UrbanSound8K – 8,732 audio recordings across 10 classes.

Dataset: https://urbansounddataset.weebly.com/urbansound8k.html

The dataset is not included in this repository.

## Model Performance
- Test Accuracy: 83.87%
- Macro Precision: 85.91%
- Macro Recall: 85.28%
- Macro F1-score: 84.82%

## Features
- Audio upload and classification
- CNN-based sound prediction
- Confidence score generation
- Top-3 predictions
- Prediction history
- PostgreSQL database integration
- FastAPI backend
- Interactive API documentation

## Installation
1. Clone this repository.
2. Create a Python virtual environment.
3. Install dependencies from requirements.txt.
4. Download and configure the UrbanSound8K dataset.
5. Configure PostgreSQL credentials.
6. Download or train the model checkpoint.
7. Start the FastAPI backend.
8. Start the frontend.

## Author
Danush
