# Face Mask Detection System

A real-time **Face Mask Detection System** built using Python, OpenCV, and Deep Learning (TensorFlow/Keras). The system detects faces in real-time video streams or images and classifies whether each person is wearing a face mask.

---

## Project Structure

```text
Face-Mask-Detection-System/
├── face_detector/
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── mask_check.py              # Main script for face mask detection
├── open_video_shell.py        # Video stream / shell execution handler
├── mask_detector.model        # Trained MobileNetV2 / Keras mask classifier model
├── plot.png                   # Training loss and accuracy curve
└── README.md
```

---

## Features
* **Two-Stage Detection Pipeline:** Uses OpenCV's Caffe-based SSD face detector (`face_detector/`) to locate faces, followed by a trained Keras classifier (`mask_detector.model`) to predict mask usage.
* **Real-Time Webcam Support:** Detects multiple faces simultaneously with bounding boxes and confidence scores (`Mask` vs. `No Mask`).
* **Training Performance Visualization:** Includes `plot.png` illustrating model training/validation accuracy and loss metrics.

---

## Tech Stack
* **Language:** Python 3.x
* **Computer Vision:** OpenCV (`cv2`)
* **Deep Learning:** TensorFlow / Keras
* **Numerical Computing:** NumPy, Imutils

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Face-Mask-Detection-System
   ```

2. **Install required dependencies:**
   ```bash
   pip install tensorflow keras opencv-python numpy imutils
   ```

3. **Run the detection script:**
   ```bash
   python mask_check.py
   ```
   *(Or run `python open_video_shell.py` depending on your preferred entry point.)*

---

## Model Training Performance
![Training Loss and Accuracy](plot.png)
