# Baggage Threat Scanner

An ML-powered X-ray baggage screening system that detects potentially prohibited objects in baggage images using YOLOv8, with Grad-CAM visual explanations.

## Overview

Baggage Threat Scanner uses computer vision to identify suspicious objects in X-ray baggage scans. It combines object detection with visual explainability to make model predictions easier to inspect.

## Features

- **Object Detection:** YOLOv8-based detection across 12 threat categories.
- **REST API:** FastAPI backend for image inference.
- **Annotated Output:** Returns images with detected objects and bounding boxes.
- **Explainable AI:** Grad-CAM heatmaps highlight image regions influencing a selected detection.
- **Model Information:** API endpoint exposes model classes and metadata.

## Tech Stack

- Python
- PyTorch
- Ultralytics YOLOv8
- FastAPI
- OpenCV
- Grad-CAM

## Detected Classes

Baton, Pliers, Hammer, Powerbank, Scissors, Wrench, Gun, Bullet, Sprayer, HandCuffs, Knife, and Lighter.

## Project Structure

```text
baggage-threat-scanner/
├── app/
│   ├── explainability/
│   │   └── gradcam.py
│   ├── inference.py
│   ├── main.py
│   └── visualization.py
├── models/
│   └── last.pt
├── notebooks/
├── .gitignore
└── README.md
```

## Getting Started

```bash
git clone <repository-url>
cd baggage-threat-scanner

python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.main:app --reload
```

API documentation is available at `http://127.0.0.1:8000/docs`.


The prediction endpoint accepts an image and supports optional annotated output and Grad-CAM explanations.

## Explainability

Grad-CAM is used to visualize regions of the X-ray image that contribute to a selected detection. This provides an additional interpretability layer alongside the model's predicted class, confidence, and bounding box.
