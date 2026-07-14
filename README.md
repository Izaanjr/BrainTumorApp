# 🧠 NeuroScan AI — Brain Tumor Classification

A Streamlit web app that classifies brain MRI scans using deep learning (ResNet50, EfficientNetB0, and a custom DSFF-Net model).

## Features
- Upload an MRI scan and get an instant tumor classification
- Multiple model backends: ResNet50, EfficientNetB0, custom DSFF-Net
- Clean, clinical-style dashboard UI

## Tech Stack
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

## Getting Started

```bash
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** Trained model files (`.keras`) are not included in this repo due to size. Place your trained models (`ResNet50_Final.keras`, `EfficientNetB0_Final.keras`, `DSFF_Net_Final.keras`) in the project root before running.

## Project Structure
```
BrainTumorApp/
├── app.py              # Streamlit application
├── requirements.txt    # Python dependencies
├── Training/            # (not tracked) training dataset
└── Testing/             # (not tracked) test dataset
```
