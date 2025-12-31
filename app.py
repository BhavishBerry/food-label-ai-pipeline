
import io
import os
import base64
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from PIL import Image
from ultralytics import YOLO
from src.pipeline import FoodLabelPipeline

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

BINARY_MODEL_PATH = r"c:\Users\berry\Downloads\python projects\label_detector_app\custom_cnn_foodlabel02.pth"
YOLO_MODEL_PATH = r"c:\Users\berry\Downloads\python projects\label_detector_app\best.pt"
CLASSIFIER_INPUT_SIZE = (128, 128)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# ARCHITECTURE (SimpleCNN)
# ============================================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.flatten_size = 128 * 16 * 16
        self.fc1 = nn.Linear(self.flatten_size, 512)
        self.fc2 = nn.Linear(512, 2)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, self.flatten_size)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ============================================================================
# LOAD MODELS
# ============================================================================
print("[INFO] Loading Binary Classifier...")
binary_model = SimpleCNN()
if os.path.exists(BINARY_MODEL_PATH):
    try:
        checkpoint = torch.load(BINARY_MODEL_PATH, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
             binary_model.load_state_dict(checkpoint['state_dict'])
        elif isinstance(checkpoint, dict):
             binary_model.load_state_dict(checkpoint)
        else:
             binary_model = checkpoint
        binary_model.to(device)
        binary_model.eval()
        print("[SUCCESS] Binary Classifier Loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load binary model: {e}")
else:
    print(f"[ERROR] Model file not found: {BINARY_MODEL_PATH}")

print("[INFO] Loading YOLO Model...")
yolo_model = None
if os.path.exists(YOLO_MODEL_PATH):
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print("[SUCCESS] YOLO Model Loaded")
else:
    print(f"[ERROR] YOLO Model not found: {YOLO_MODEL_PATH}")

print("[INFO] Initializing OCR Pipeline...")
pipeline = FoodLabelPipeline()


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def preprocess_image(image_bytes):
    # Convert bytes to PIL Image
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    # Resize for binary classifier
    img_resized = img.resize(CLASSIFIER_INPUT_SIZE)
    # Convert to Numpy
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    # HWC -> CHW
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return img_tensor, img

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_binary', methods=['POST'])
def predict_binary_route():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    
    try:
        # Run Binary Prediction
        tensor, _ = preprocess_image(img_bytes)
        tensor = tensor.to(device)
        
        with torch.no_grad():
            outputs = binary_model(tensor)
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
        
        # 0 = NOT_LABEL, 1 = LABEL (Adjust if needed)
        is_label = (pred.item() == 1)
        
        return jsonify({
            'label': 'LABEL' if is_label else 'NOT_LABEL',
            'confidence': float(conf.item()),
            'is_label': is_label
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_yolo', methods=['POST'])
def predict_yolo_route():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    
    try:
        # Save temp file for YOLO or use CV2 conversion
        # Use PIL -> OpenCV
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        # Run YOLO
        results = yolo_model(frame)
        res_plotted = results[0].plot()
        
        # Convert back to base64 for display
        _, buffer = cv2.imencode('.jpg', res_plotted)
        encoded_string = base64.b64encode(buffer).decode('utf-8')
        
        count = len(results[0].boxes)
        analysis_result = None

        if count > 0:
             # Run Pipeline on the first box
             # 1. Get box coordinates
             box = results[0].boxes[0]
             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
             x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
             
             # 2. Crop with padding (expand box by 10% for better OCR)
             h, w = frame.shape[:2]
             box_w, box_h = x2 - x1, y2 - y1
             pad_x, pad_y = int(box_w * 0.1), int(box_h * 0.1)
             x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
             x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
             
             if x2 > x1 and y2 > y1:
                 crop = frame[y1:y2, x1:x2]
                 try:
                    # 3. Process
                    print(f"[INFO] Processing crop with pipeline... Crop shape: {crop.shape}")
                    analysis_result = pipeline.process(crop)
                    print(f"[INFO] Pipeline result: {analysis_result}")
                 except Exception as pipe_err:
                     import traceback
                     print(f"[ERROR] Pipeline error: {pipe_err}")
                     traceback.print_exc()

        return jsonify({
            'image_data': encoded_string,
            'count': count,
            'analysis': analysis_result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Get local IP
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    print("="*60)
    print(f"STARTING SERVER.")
    print(f"ON IPHONE, GO TO: http://{local_ip}:5000")
    print("="*60)
    
    app.run(host='0.0.0.0', port=5000, debug=False)
