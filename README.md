# AI/ML Engineer Assessment - Image Classification

## Overview
This project implements an end-to-end image classification pipeline for the **Ants vs Bees** dataset. It demonstrates:
- Data processing and augmentation in PyTorch.
- Training two models: A Custom CNN (Baseline) and a ResNet18 (Transfer Learning).
- Evaluation with confusion matrices and failure analysis.
- Serving predictions via a FastAPI interface.
- Dockerization for deployment.

## Project Structure
- `src/`: Source code for training and inference.
- `api/`: FastAPI application and Dockerfile.
- `data/`: Dataset storage.
- `models/`: Envisioned directory for saved models (saved in root currently as .pth).

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Data
Download and extract the dataset:
```bash
python -m src.download_data
```

### 2. Train Models
Train the baseline SimpleCNN:
```bash
python src/train.py --model simple --epochs 10
```

Train the Transfer Learning model (ResNet18):
```bash
python src/train.py --model resnet --epochs 10
```

### 3. Evaluate
Generate classification reports and visualizations:
```bash
python src/evaluate.py --model resnet
```
This will save `resnet_confusion_matrix.png` and `resnet_failures.png`.

### 4. Run Inference API
Start the server:
```bash
uvicorn api.app:app --reload
```
Test with curl:
```bash
curl -X POST "http://localhost:8000/predict" -H "accept: application/json" -H "Content-Type: multipart/form-data" -F "file=@/path/to/ant.jpg"
```

### 5. Docker
Build and run the containerized application:
```bash
# Build
docker build -t img-classifier .

# Run
docker run -p 8000:8000 img-classifier
```


## Decisions & Trade-offs
- **Dataset**: Chosen "Ants vs Bees" as it's a small, real-world dataset perfect for demonstrating Transfer Learning efficacy over a baseline CNN.
- **Models**: 
    - *SimpleCNN*: To establish a baseline and show understanding of CNN mechanics.
    - *ResNet18*: A standard, efficient backbone for transfer learning. chosen for its balance of speed and accuracy.
- **Compute**: Training is optimized for CPU/Laptop deployment (batch size 32, ResNet18).
