# 🦺 HardHat Safety Sentinel: YOLOv8 Helmet Detection Dashboard

[![Streamlit App](https://static.streamlit.io/badge_gradient.svg)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)](https://github.com/ultralytics/ultralytics)

An AI-powered computer vision dashboard designed to automate safety monitoring on industrial sites and construction zones. Built using a fine-tuned **YOLOv8** object detection model and a responsive, modern **Streamlit** dashboard framework, this application detects worker heads and classifies whether they are wearing protective helmets in real-time.

---

## 📌 Project Overview

In industrial and construction environments, wearing a safety helmet (hardhat) is critical for preventing head injuries and complying with OSHA regulations. The **HardHat Safety Sentinel** provides automated visual surveillance capability.

Starting with a pre-trained YOLOv8 architecture, the model was fine-tuned on an annotated dataset to categorize two classes:
- `Head`: Worker head without a helmet (represents a critical safety violation).
- `Helmet`: Worker head protected by a hardhat (represents safety compliance).

The companion dashboard provides safety managers with an intuitive UI to adjust confidence thresholds, perform inference on uploaded or sample images, review detection logs, download annotated outputs, and monitor site-wide compliance statistics.

---

## ✨ Features

- **⚡ Real-Time YOLOv8 Inference**: Processes images in milliseconds using cached PyTorch weights.
- **🎛️ Dual-Threshold Adjustments**: Dynamic sidebar controls for Confidence Threshold and Intersection-over-Union (IoU) NMS thresholds.
- **🚨 Dynamic Alert Banner**: Computes site compliance instantly—triggering critical crimson warnings if unprotected heads are found, and emerald success banners if safety standards are fully met.
- **📊 Detailed Analytics**: Integrates dynamic pandas DataFrames containing coordinates and confidence levels, alongside custom Matplotlib distribution charts.
- **💾 Export & Downloads**: Allows safety managers to download both the annotated compliance images and raw tabular CSV data directly from the browser.
- **🎨 Glassmorphism Theme**: Custom UI enhancements, soft card overlays, responsive columns, and Google Font (Inter) integration for a sleek portfolio-grade appearance.
- **📦 Pre-configured Demo**: Automatically downloads stock images from Unsplash on first launch to allow instant evaluation without uploading files.

---

## 📂 Project Structure

```
helmet_project/
│
├── app.py                     # Streamlit frontend application dashboard
├── requirements.txt           # Python library dependencies
├── README.md                  # Project portfolio showcase documentation
├── .gitignore                 # Files excluded from git tracking
│
├── assets/                    # Presentation assets
│   └── custom.css             # Glassmorphism layout and design styles
│
├── model/                     # Deep learning weights directory
│   └── best.pt                # Fine-tuned YOLOv8 model weights
│
├── utils/                     # Modular software architecture utilities
│   ├── inference.py           # Model loading, validation, and prediction code
│   ├── visualization.py       # OpenCV box overlays and Matplotlib charts
│   └── helpers.py             # App initializer and sample downloader
│
├── sample_images/             # Cached stock images for quick trial runs
│   ├── sample_1.jpg           # Construction worker with a yellow hardhat
│   └── sample_2.jpg           # Worker wearing a white hardhat and vest
│
└── outputs/                   # Output storage for processed images
```

---

## 📊 Dataset Information

The model was trained on the Roboflow **HardHat Detection Dataset**:
- **Dataset Size:** 3,907 images
- **Train/Val/Test Split:** 2,739 / 782 / 386 images
- **Classes (2):**
  - ID 0: `head` (unprotected)
  - ID 1: `helmet` (compliant)

---

## 🚀 Installation & Local Execution

### 1. Prerequisites
Ensure you have **Python 3.10** or higher installed.

### 2. Clone the Repository
```bash
git clone https://github.com/yourusername/helmet-detector.git
cd helmet-detector
```

### 3. Create a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```
*The app will automatically download stock sample images and open in your default browser at `http://localhost:8501`.*

---

## 🌐 Cloud Deployment (Streamlit Community Cloud)

This repository is configured to be deployed directly on **Streamlit Community Cloud**:

1. Push your project files (including the `model/best.pt` file) to a public GitHub repository.
2. Sign in to [Streamlit Share](https://share.streamlit.io/).
3. Click **New app**, select your repository, branch, and specify `app.py` as the entrypoint file.
4. Click **Deploy**. Streamlit Cloud will parse `requirements.txt` and build the application automatically.

---

## 🔮 Future Improvements

- **🎥 Live Video Stream Inference**: Extend the inference pipeline to support RTSP/HTTP surveillance camera feeds or local webcams using Streamlit WebRTC.
- **📧 Automated Notifications**: Add notification integration (e.g., Slack Webhooks or Twilio SMS) to alert safety teams instantly when a safety violation is detected.
- **🗄️ compliance Logging Database**: Connect the dashboard to a SQL/NoSQL database (like SQLite or Supabase) to log site compliance statistics over time for audit reporting.
- **🤖 Model Scaling**: Test the dashboard against heavier YOLOv8 models (`YOLOv8m` or `YOLOv8x`) or next-gen models like `YOLO11` for increased localization accuracy.
- **🕒 Object Tracking**: Integrate a tracking algorithm (like ByteTrack or DeepSORT) to count unique workers and calculate safety durations.
