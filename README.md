# Maritime Thermal Object Detection and Tracking using YOLO26x and BoT-SORT

## Overview

This project presents an end-to-end maritime thermal object detection and multi-object tracking pipeline for Long-Wave Infrared (LWIR) imagery.

The system is designed to detect and track various maritime objects under low-light and nighttime conditions using a fine-tuned YOLO26x detector and the BoT-SORT tracking algorithm.

---

## Features

* Fine-tuned YOLO26x model for thermal maritime object detection
* Multi-object tracking using BoT-SORT
* Thermal image preprocessing using CLAHE and Bilateral Filtering
* Supports video inference
* Supports 16 maritime object classes

---

## Pipeline

```
Thermal Video
      │
      ▼
Image Preprocessing (CLAHE + Bilateral Filter)
      │
      ▼
YOLO26x Detection
      │
      ▼
BoT-SORT Tracking
      │
      ▼
Tracked Output Video
```

---

## Dataset Structure

```
MaritimeThermalYolo/
├── dataset_preprocessed/
│   ├── train/
│   ├── valid/
│   └── test/
├── weights/
│   └── yolo26x.pt
├── data.yaml
├── train.py
├── requirements.txt
└── README.md
```

> **Note:** The dataset and pretrained model weights are not included in this repository due to their large size.

---

## Supported Classes

* boat
* bulk carrier
* canoe
* container ship
* fishing boat
* fishing trawler
* liner
* motorboat
* sailboat
* ship
* tall buoy
* tugboat
* unknown boat
* warship
* yacht
* person

---

## Training

The YOLO26x model was fine-tuned on a custom maritime thermal dataset using the Ultralytics framework.

---

## Requirements

* Python 3.11+
* PyTorch
* Ultralytics
* OpenCV

Install the required packages:

```bash
git clone https://github.com/yourusername/MaritimeThermalYolo.git

cd MaritimeThermalYolo

python -m venv venv

# Windows
venv\Scripts\activate

# Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## Training

```bash
python train.py
```

---

## Detection and Tracking

```bash
python inference.py
```

---

## Results

The trained model detects and tracks multiple maritime objects in thermal videos using YOLO26x and BoT-SORT, producing annotated videos with persistent object IDs.

---

## Technologies Used

* Python
* PyTorch
* Ultralytics YOLO26x
* OpenCV
* BoT-SORT
* CUDA

---

## Future Improvements

* Thermal-specific ReID model
* Frequency-domain feature extraction
* RGB–Thermal fusion
* Edge deployment
* Adaptive thermal preprocessing

---

## Acknowledgements

This project was developed for research and educational purposes to explore deep learning-based maritime thermal object detection and multi-object tracking.
