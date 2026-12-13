# Face Liveness Detection

An end-to-end AI engineering proof of concept for face anti-spoofing classification using PyTorch, MobileNetV3, FastAPI and Docker.

## Overview

This project demonstrates a complete machine learning lifecycle, from raw dataset processing and model training to evaluation, REST API serving and containerized deployment.

## Features

- Automated dataset integrity validation
- Video frame extraction using OpenCV
- SHA-256 image deduplication
- Subject-disjoint training, validation and testing splits
- Transfer learning using MobileNetV3-Small
- Class imbalance handling using weighted cross-entropy loss
- GPU-accelerated model training
- REST API with image validation
- CPU-based Docker deployment

## System Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Engineering Pipeline]
    B --> C[Processed Dataset]
    C --> D[MobileNetV3 Training]
    D --> E[Model Checkpoint]
    E --> F[Model Evaluation]
    E --> G[Inference Engine]
    G --> H[FastAPI]
    H --> I[Docker Container]
    I --> J[Client Application]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch, Torchvision |
| Model | MobileNetV3-Small |
| Image processing | OpenCV, Pillow |
| Data processing | Pandas, NumPy |
| Evaluation | Scikit-learn, Matplotlib |
| API | FastAPI, Uvicorn |
| Containerization | Docker |
| GPU acceleration | NVIDIA CUDA |

## Dataset

Dataset: [Real vs Fake Anti-Spoofing Video Classification](https://www.kaggle.com/datasets/trainingdatapro/real-vs-fake-anti-spoofing-video-classification)

The dataset contains 15 genuine reference photographs and 15 corresponding mask-attack videos.

After preprocessing, 165 images were generated.

| Split | Subjects | Live | Spoof |
|---|---:|---:|---:|
| Training | 9 | 9 | 90 |
| Validation | 3 | 3 | 30 |
| Testing | 3 | 3 | 30 |
| Total | 15 | 15 | 150 |

Subject-disjoint splitting was implemented to prevent subject overlap between training, validation and testing sets.

## Model Configuration

- Architecture: MobileNetV3-Small
- Pretrained weights: ImageNet
- Input resolution: 224 × 224
- Batch size: 8
- Epochs: 15
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Weighted Cross-Entropy
- Checkpoint selection: Validation Macro F1-score
- Training hardware: NVIDIA GTX 1650 Ti

## Experimental Results

| Metric | Result |
|---|---:|
| Test accuracy | 96.97% |
| Macro F1-score | 0.9201 |
| APCER | 3.33% |
| BPCER | 0.00% |
| ACER | 1.67% |

### Confusion Matrix

![Confusion Matrix](reports/confusion_matrix.png)

The model correctly classified 32 of 33 test images from three held-out subjects.

These results are preliminary image-level measurements and do not establish production-grade biometric security performance.

## Project Structure

```text
face-liveness/
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
├── reports/
├── app.py
├── requirements.txt
├── requirements-train.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Installation and Training

Create a Python virtual environment and install the training dependencies.

```bash
python -m venv .venv
```

Activate the virtual environment and run:

```bash
pip install -r requirements-train.txt
```

For GPU training, install compatible CUDA-enabled PyTorch packages following the official PyTorch installation instructions.

Download the original dataset separately and extract it into `data/raw/`.

Run the data pipeline, training and evaluation scripts from the project root.

```bash
python src/data_pipeline.py
python src/train.py
python src/evaluate.py
```

## Local API Deployment

After generating `models/best_model.pt`, start the API:

```bash
python -m uvicorn app:app --port 8080
```

Swagger documentation:

http://localhost:8080/docs

## Docker Deployment

Build the Docker image:

```bash
docker build -t face-liveness:1.0 .
```

Run the container using PowerShell:

```powershell
docker run --rm --name face-liveness-api -p 127.0.0.1:8080:8000 --mount "type=bind,source=$($PWD.Path)\models,target=/app/models,readonly" face-liveness:1.0
```

The Docker container uses CPU-only PyTorch for portable inference.

A locally generated model checkpoint is required.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Model health status |
| POST | /predict | Image classification |

### Example Response

Illustrative prediction response:

```json
{
    "prediction": "spoof",
    "confidence": 0.8326,
    "probabilities": {
        "live": 0.1674,
        "spoof": 0.8326
    },
    "inference_time_ms": 19.03
}
```

## Limitations

- The dataset contains only 15 independent subjects.
- The dataset has a 1:10 class imbalance.
- Genuine samples are reference photographs rather than verified live captures.
- The model may learn differences between photographs and video frames.
- Only a limited category of spoofing attacks is represented.
- Confidence scores are not calibrated.
- Face detection and temporal liveness verification are not implemented.
- The system is not suitable for production authentication.

## Future Improvements

- Larger and more diverse datasets
- Face detection and alignment
- Video-based temporal liveness detection
- Cross-dataset evaluation
- Model optimization using ONNX
- Automated API testing and CI/CD
- Cloud deployment

## Dataset Attribution

The original dataset is provided by TrainingDataPro through Kaggle.

The dataset and trained model weights are not redistributed in this repository pending licensing clarification.

## Author

Muhammad Zarif Iskandar

Computer Science — Multimedia Computing

Universiti Putra Malaysia (UPM)