# 🏷️ Food Label Detection & Analysis Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Status-Work%20In%20Progress-orange" alt="WIP">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-yellow?logo=yolo" alt="YOLOv8">
  <img src="https://img.shields.io/badge/Flask-Backend-black?logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/React%20Native-Expo-61DAFB?logo=expo" alt="Expo">
</p>

> ⚠️ **Note**: This project is currently a **work in progress**. The binary classifier and YOLO detection are functional, but the OCR nutrient extraction pipeline is still being improved.

An end-to-end computer vision pipeline that **detects food labels**, **extracts nutritional information** via OCR, and provides **real-time health evaluations** using a traffic-light system. Built with a custom CNN classifier, YOLOv8 object detection, EasyOCR, and a rule-based health analyzer.

---

## 📖 Table of Contents

- [Features](#-features)
- [Project Journey](#-project-journey)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Endpoints](#-api-endpoints)
- [Project Structure](#-project-structure)
- [Future Work](#-future-work)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Real-time Label Detection** | Binary classifier continuously scans camera feed to detect food labels |
| **Object Detection** | YOLOv8 precisely localizes nutrition tables on packaging |
| **OCR Extraction** | EasyOCR extracts text from detected label regions |
| **Smart Text Cleaning** | Handles common OCR errors (e.g., `sodlum` → `sodium`) |
| **Nutrient Parsing** | Regex-based extraction of calories, fat, sugar, sodium, protein |
| **Health Evaluation** | UK Traffic Light system thresholds for instant health verdicts |
| **Mobile App** | Cross-platform Expo React Native app with live camera scanning |
| **Web Interface** | Browser-based scanner for desktop testing |

---

## 🚀 Project Journey

This project evolved through several research and development phases. Here's our complete journey:

### Phase 1: Problem Definition & Data Collection
We started with a simple question: *"Can we automatically analyze food labels and tell users if a product is healthy?"*

The initial challenge was finding the right approach:
- **Data Collection**: Gathered ~500+ images of food packaging with nutritional labels
- **Annotation**: Manually annotated nutrition tables and ingredient lists using LabelImg
- **Class Definition**: Defined primary classes - `nutrition_table`, `ingredients`, `label_text`

### Phase 2: Binary Classification (Is This a Label?)
Before running expensive object detection, we needed a fast "gatekeeper" to check if the camera is even looking at a food label.

**Training Journey:**
1. **`food_label_classification(test)_01.ipynb`**: Initial experiments with transfer learning (ResNet18) - achieved ~85% accuracy but was too slow for real-time inference
2. **Custom SimpleCNN Architecture**: Built a lightweight 3-layer CNN specifically optimized for 128×128 input
   - Conv layers: 32 → 64 → 128 filters
   - MaxPooling after each conv layer
   - Dropout (0.5) for regularization
3. **Result**: `custom_cnn_foodlabel02.pth` - Fast inference (~10ms) with 92% accuracy

### Phase 3: Object Detection (Where is the Nutrition Table?)
With the gatekeeper in place, we needed precise localization of nutrition information.

**YOLO Training Journey:**
1. **`annotated_photos_03.ipynb`**: Dataset preparation and annotation verification
2. **`yolo_dataset01_05.ipynb`**: Dataset conversion to YOLO format with train/val splits
3. **`label_model_test_and_improvements_02.ipynb`**: Initial YOLOv8n training
   - mAP50: 0.617 → 0.647 after augmentation tuning
   - mAP50-95: 0.593
4. **`food_label_classification_04.ipynb`**: Final model refinements and export

**Result**: `best.pt` - YOLOv8 model achieving ~65% mAP, sufficient for clear packaging photos

### Phase 4: Post-Detection Pipeline (AI Collaboration Phase)
This phase was completed with AI pair-programming assistance, focusing on modularity and explainability:

1. **OCR Module** (`src/ocr.py`): 
   - Initially tried Tesseract - poor results on curved/stylized label text
   - Switched to EasyOCR - much better accuracy on varied fonts and orientations

2. **Text Cleaner** (`src/text_cleaner.py`):
   - Built correction dictionary for common OCR mistakes
   - Normalized whitespace and nutrition keywords

3. **Nutrient Parser** (`src/nutrient_parser.py`):
   - Regex patterns for energy/calories, fats, sugar, sodium, protein
   - Unit conversion handling (g ↔ mg, salt ↔ sodium)

4. **Health Evaluator** (`src/health_evaluator.py`):
   - Implemented UK Traffic Light System thresholds:
     - 🔴 High Sugar: >22.5g per 100g
     - 🔴 High Fat: >17.5g per 100g
     - 🔴 High Sat. Fat: >5.0g per 100g
     - 🔴 High Sodium: >600mg per 100g

### Phase 5: Integration & Deployment
Brought everything together into a cohesive system:

1. **Flask Backend** (`app.py`): Unified API serving both binary classification and YOLO detection
2. **Live Testing** (`live_test.py`): Desktop testing with webcam/IP camera support
3. **Web Interface** (`templates/index.html`): Browser-based scanner for desktop
4. **Mobile App** (`mobile_app/`): Full Expo React Native app with:
   - IP address configuration screen
   - Real-time binary classification loop (1 FPS)
   - Capture button that triggers YOLO + full pipeline
   - Beautiful result display with health verdicts and warnings

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INPUT (Camera Frame)                     │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  STAGE 1: BINARY CLASSIFIER (SimpleCNN)                           │
│  ┌───────────┐                                                    │
│  │ 128×128   │  →  Conv(32) → Conv(64) → Conv(128)  →  FC  →     │
│  │ RGB Image │     + MaxPool   + MaxPool   + MaxPool     ↓        │
│  └───────────┘                                       LABEL/NOT    │
└───────────────────────────────┬───────────────────────────────────┘
                                │ If LABEL detected...
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  STAGE 2: OBJECT DETECTION (YOLOv8)                               │
│  Detects: nutrition_table, ingredients, label_text               │
│  Returns: Bounding boxes with confidence scores                   │
└───────────────────────────────┬───────────────────────────────────┘
                                │ Crop detected region
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  STAGE 3: POST-OCR PIPELINE                                       │
│                                                                   │
│  ┌─────────┐    ┌──────────────┐    ┌─────────────┐    ┌───────┐ │
│  │ EasyOCR │ →  │ Text Cleaner │ →  │ Nutrient    │ →  │Health │ │
│  │         │    │              │    │ Parser      │    │Eval.  │ │
│  └─────────┘    └──────────────┘    └─────────────┘    └───────┘ │
│                                                                   │
│  Raw Text  →  Cleaned Text  →  Structured Data  →  Health Report │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  OUTPUT                                                            │
│  {                                                                 │
│    "verdict": "Unhealthy",                                        │
│    "warnings": ["High Sugar (45g > 22.5g)"],                      │
│    "positives": [],                                               │
│    "nutrients": { "energy_kcal": 250, "sugar_g": 45, ... }        │
│  }                                                                 │
└───────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Binary Classifier** | PyTorch (Custom SimpleCNN) |
| **Object Detection** | Ultralytics YOLOv8 |
| **OCR Engine** | EasyOCR |
| **Backend** | Flask + Flask-CORS |
| **Mobile App** | React Native (Expo) |
| **Image Processing** | OpenCV, PIL |
| **Frontend** | HTML/CSS/JavaScript |

---

## 📦 Installation

### Prerequisites
- **Python 3.8+** ([Download](https://www.python.org/downloads/))
- **Node.js 18+** ([Download](https://nodejs.org/)) - for mobile app only
- **Expo Go App** on your phone ([iOS](https://apps.apple.com/app/expo-go/id982107779) / [Android](https://play.google.com/store/apps/details?id=host.exp.exponent))
- **CUDA-capable GPU** (optional but recommended for faster inference)

---

## 🚀 Quick Start

### Step 1: Clone the Repository

```bash
git clone https://github.com/BhavishBerry/food-label-ai-pipeline.git
cd food-label-ai-pipeline
```

### Step 2: Set Up Python Backend

**Windows:**
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

**Linux/Mac:**
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### GPU Support (Optional but Recommended)

For faster inference with NVIDIA GPU:

```bash
# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# If CUDA is NOT available, reinstall PyTorch with CUDA support:
# Visit https://pytorch.org/get-started/locally/ for your specific CUDA version
# Example for CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Example for CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

> **Note**: GPU acceleration speeds up all three models: Binary Classifier, YOLOv8, and EasyOCR.

### Step 3: Download Model Weights

You need two model files in the project root directory:
- `custom_cnn_foodlabel02.pth` - Binary classifier (~65MB)
- `best.pt` - YOLOv8 detection model (~6MB)

> **Note**: These files are not included in the repository due to size. Contact the maintainer or train your own models using the notebooks in `notebooks/`.

### Step 4: Start the Backend Server

**Windows (using virtual environment):**
```bash
.venv\Scripts\python.exe app.py
```

**Or if you have the venv activated:**
```bash
python app.py
```

You'll see output like:
```
============================================================
STARTING SERVER.
ON IPHONE, GO TO: http://192.168.1.X:5000
============================================================
```

**⚠️ Important**: Note down the IP address shown (e.g., `192.168.1.X`) - you'll need this for the mobile app!

---

## 📱 Mobile App Setup

### Step 1: Install Dependencies

```bash
cd mobile_app
npm install
```

### Step 2: Start Expo Development Server

```bash
npx expo start
```

### Step 3: Connect Your Phone

1. Make sure your **phone and laptop are on the same WiFi network**
2. Open the **Expo Go** app on your phone
3. Scan the **QR code** shown in the terminal
4. When the app loads, enter the **IP address** from Step 4 above (e.g., `192.168.1.X`)
5. Tap **"START CAMERA"**

### Step 4: Scan a Food Label!

1. Point your camera at a food product's nutritional label
2. Wait for **"LABEL DETECTED"** status (green indicator)
3. Tap the **capture button** (white circle)
4. View the health analysis results!

---

## 🖥️ Alternative: Desktop Testing

### Option A: Live Webcam Testing

```bash
python live_test.py
```

**Controls:**
| Key | Action |
|-----|--------|
| `SPACEBAR` | Capture frame (when LABEL detected) |
| `R` | Return to live feed |
| `Q` | Quit |

### Option B: Web Browser Interface

1. Start the server: `python app.py`
2. Open `http://localhost:5000` in your browser
3. Allow camera access when prompted
4. The web interface works similar to the mobile app

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| **"No module named 'easyocr'"** | Run `pip install -r requirements.txt` |
| **Mobile app can't connect** | Ensure phone & laptop are on same WiFi |
| **Camera not working** | Check camera permissions in app settings |
| **OCR returns garbage text** | Ensure label is flat and well-lit |
| **Model files missing** | Download `.pth` and `.pt` files to project root |

---

## 🔌 API Endpoints

### `POST /predict_binary`
Quick check if image contains a food label.

**Request:**
```
Content-Type: multipart/form-data
image: <image file>
```

**Response:**
```json
{
  "label": "LABEL",
  "confidence": 0.95,
  "is_label": true
}
```

### `POST /predict_yolo`
Full detection + analysis pipeline.

**Request:**
```
Content-Type: multipart/form-data
image: <image file>
```

**Response:**
```json
{
  "image_data": "<base64 encoded annotated image>",
  "count": 1,
  "analysis": {
    "raw_text": ["Nutrition Facts", "Calories 250", ...],
    "clean_text": "nutrition facts calories 250 ...",
    "nutrients": {
      "energy_kcal": 250,
      "sugar_g": 12,
      "sodium_mg": 480,
      ...
    },
    "health": {
      "verdict": "Moderate",
      "warnings": [],
      "positives": ["Low Sugar"]
    }
  }
}
```

---

## 📁 Project Structure

```
label_detector_app/
├── app.py                         # Flask server (main entry point)
├── live_test.py                   # Desktop webcam testing script
├── custom_cnn_foodlabel02.pth     # Binary classifier weights
├── best.pt                        # YOLOv8 trained weights
│
├── src/                           # Post-OCR Pipeline
│   ├── pipeline.py               # Main pipeline orchestrator
│   ├── ocr.py                    # EasyOCR wrapper
│   ├── text_cleaner.py           # OCR error corrections
│   ├── nutrient_parser.py        # Regex-based nutrient extraction
│   └── health_evaluator.py       # Traffic light health analysis
│
├── mobile_app/                    # Expo React Native App
│   ├── App.js                    # Main mobile app component
│   ├── package.json              # Dependencies
│   └── app.json                  # Expo configuration
│
├── templates/
│   └── index.html                # Web interface
│
└── README.md                      # This file
```

---

## 🔮 Future Work

- [ ] **Multi-language OCR Support** - Add support for non-English labels
- [ ] **Ingredient Analysis** - Parse and flag allergens/additives
- [ ] **Database Integration** - Store scan history and user preferences
- [ ] **Offline Mode** - On-device inference for mobile app
- [ ] **Barcode Scanning** - Cross-reference with product databases
- [ ] **Diet Compatibility** - Check against keto/vegan/diabetic requirements

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">
  Made with ❤️ for healthier food choices
</p>
