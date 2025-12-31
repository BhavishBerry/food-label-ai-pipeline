"""
LIVE CAMERA TESTING SCRIPT
===========================
This script runs a live camera feed with:
1. Real-time binary classification (LABEL / NOT_LABEL)
2. YOLO detection on captured frames

KEYBOARD CONTROLS:
- SPACEBAR: Capture frame and run YOLO detection (only when LABEL is detected)
- 'r': Return to live feed after viewing YOLO results
- 'q': Quit the application

REQUIREMENTS:
- pip install opencv-python torch torchvision ultralytics
"""

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from ultralytics import YOLO
from src.pipeline import FoodLabelPipeline

# ============================================================================
# CONFIGURATION
# ============================================================================

# ABSOLUTE PATHS to your models
# (Using loose files found in the directory)
BINARY_MODEL_PATH = r"c:\Users\berry\Downloads\python projects\label_detector_app\custom_cnn_foodlabel02.pth"
YOLO_MODEL_PATH = r"c:\Users\berry\Downloads\python projects\label_detector_app\best.pt"

# CAMERA SETUP
# ----------------------------------------------------------------------------
# Valid options:
# 1. 0, 1, 2... for USB Webcams
# 2. URL string for IP Camera (e.g., from "IP Webcam" app or "EpocCam")
#    Example: "http://192.168.1.5:8080/video"
# ----------------------------------------------------------------------------
# To use iPhone: 
# 1. Install "IP Webcam" or similar app on iPhone
# 2. Connect iPhone and PC to SAME WiFi
# 3. Start stream on iPhone
# 4. Replace 0 below with the 'Video' URL shown on phone screen
CAMERA_SOURCE = 0 
# CAMERA_SOURCE = "http://192.168.1.X:8080/video" # <-- UNCOMMENT AND EDIT THIS FOR IPHONE

# Binary classifier input size (Calculated from 128x16x16 output: 128x128 input)
CLASSIFIER_INPUT_SIZE = (128, 128)

# Run binary classifier every N frames (for performance)
CLASSIFY_EVERY_N_FRAMES = 5

# ============================================================================
# BINARY CLASSIFIER ARCHITECTURE
# ============================================================================

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # 128 filters * 16 * 16 spatial size (Input 128x128 -> 64 -> 32 -> 16)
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
# HELPER FUNCTIONS
# ============================================================================

def load_binary_classifier(model_path, device):
    """Load the trained binary classifier."""
    model = SimpleCNN()
    if not os.path.exists(model_path):
        print(f"[ERROR] Binary model not found at {model_path}")
        return None

    try:
        checkpoint = torch.load(model_path, map_location=device)
        # Handle state_dict vs full model
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
             model.load_state_dict(checkpoint['state_dict'])
        elif isinstance(checkpoint, dict):
             model.load_state_dict(checkpoint)
        else:
             model = checkpoint
        
        model.to(device)
        model.eval()
        print(f"[INFO] Binary classifier loaded from: {model_path}")
        return model
    except Exception as e:
        print(f"[ERROR] Failed to load binary classifier: {e}")
        return None


def preprocess_frame_for_classifier(frame, input_size):
    """
    Preprocess a frame for the binary classifier.
    """
    # Resize frame
    resized = cv2.resize(frame, input_size)
    
    # Convert BGR (OpenCV) to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    normalized = rgb.astype(np.float32) / 255.0
    
    # Convert to tensor: HWC -> CHW
    tensor = torch.from_numpy(normalized).permute(2, 0, 1)
    
    # Add batch dimension
    tensor = tensor.unsqueeze(0)
    
    return tensor


def predict_binary(model, frame, input_size, device):
    """
    Run binary classification on a frame.
    Returns: (predicted_class, confidence)
    """
    # Preprocess frame
    tensor = preprocess_frame_for_classifier(frame, input_size)
    tensor = tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    return predicted.item(), confidence.item()


def run_yolo_detection(yolo_model, frame):
    """
    Run YOLO detection on a single frame.
    Returns: annotated frame with bounding boxes
    """
    # Run YOLO inference
    results = yolo_model(frame, verbose=False)
    
    # Get annotated frame with bounding boxes
    annotated_frame = results[0].plot()
    
    return annotated_frame


def draw_status_overlay(frame, status_text, is_label_detected):
    """Draw status overlay on frame."""
    display_frame = frame.copy()
    
    # Set color based on detection status
    if is_label_detected:
        color = (0, 255, 0)  # Green for LABEL detected
        bg_color = (0, 100, 0)
    else:
        color = (0, 0, 255)  # Red for NOT_LABEL
        bg_color = (0, 0, 100)
    
    # Draw semi-transparent background rectangle
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (10, 10), (500, 80), bg_color, -1)
    cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
    
    # Draw status text
    cv2.putText(
        display_frame,
        status_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA
    )
    
    # Draw instructions at bottom
    instructions = "SPACE: Capture | Q: Quit"
    cv2.putText(
        display_frame,
        instructions,
        (10, display_frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )
    
    return display_frame

# ============================================================================
# MAIN LOOP
# ============================================================================

def main():
    print("=" * 60)
    print("LIVE CAMERA TESTING SCRIPT")
    print("=" * 60)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    
    # Load binary classifier
    print("[INFO] Loading binary classifier...")
    binary_model = load_binary_classifier(BINARY_MODEL_PATH, device)
    if binary_model is None:
        print("[CRITICAL] Could not load binary classifier. Exiting.")
        return
    
    # Load YOLO model
    print("[INFO] Loading YOLO model...")
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"[CRITICAL] YOLO model not found at {YOLO_MODEL_PATH}")
        return
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print(f"[INFO] YOLO model loaded from: {YOLO_MODEL_PATH}")

    # Initialize Pipeline
    print("[INFO] Initializing OCR Pipeline...")
    pipeline = FoodLabelPipeline()

    
    # Open camera
    print(f"[INFO] Opening camera source: {CAMERA_SOURCE}")
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    
    # Warmup / Check
    if not cap.isOpened():
        print("[ERROR] Cannot open camera!")
        print("TIP: If you want to use an iPhone, make sure 'IP Webcam' app is running")
        print("and update CAMERA_SOURCE in the script.")
        return
    
    print("[INFO] Camera opened successfully!")
    print("-" * 60)
    print("CONTROLS:")
    print("  SPACEBAR - Capture frame and run YOLO (when LABEL detected)")
    print("  R        - Return to live feed after viewing results")
    print("  Q        - Quit")
    print("-" * 60)
    
    # State variables
    frame_count = 0
    is_label_detected = False
    current_confidence = 0.0
    is_frozen = False
    frozen_frame = None
    yolo_result_frame = None
    
    while True:
        if not is_frozen:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame! (Stream might have ended)")
                # If using IP camera, sometimes it drops, we could try to reconnect but simple break is safer
                break
            
            frame_count += 1
            
            # Run binary classification every N frames
            if frame_count % CLASSIFY_EVERY_N_FRAMES == 0:
                predicted_class, confidence = predict_binary(
                    binary_model, frame, CLASSIFIER_INPUT_SIZE, device
                )
                
                # Check your class index! 
                # Assuming 1 = LABEL, 0 = NOT_LABEL or similar. 
                # User didn't specify, but often 1 is positive class.
                # Adjust map below if inverted.
                is_label_detected = (predicted_class == 1) # Assuming 1 is the 'LABEL' class
                current_confidence = confidence
            
            # Create status text
            if is_label_detected:
                status_text = f"LABEL DETECTED ({current_confidence:.1%})"
            else:
                status_text = f"NOT LABEL" 
            
            # Draw overlay on frame
            display_frame = draw_status_overlay(frame, status_text, is_label_detected)
            
            # If label detected, show capture hint
            if is_label_detected:
                cv2.putText(
                    display_frame,
                    "Press SPACE to capture",
                    (10, display_frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
        
        else:
            # Show frozen/YOLO result frame
            if yolo_result_frame is not None:
                display_frame = yolo_result_frame.copy()
                # Add instruction to return
                cv2.putText(
                    display_frame,
                    "Press R to return to live feed | Q to quit",
                    (10, display_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA
                )
            else:
                display_frame = frozen_frame.copy()
        
        # Show the frame
        cv2.imshow("Live Label Detection Test", display_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            # Quit
            print("[INFO] Quitting...")
            break
        
        elif key == ord(' '):  # Spacebar
            if not is_frozen and is_label_detected:
                # Freeze frame and run YOLO
                print("[INFO] Capturing frame...")
                is_frozen = True
                frozen_frame = frame.copy()
                
                # Run YOLO detection
                print("[INFO] Running YOLO detection...")
                yolo_result_frame = run_yolo_detection(yolo_model, frozen_frame)
                
                # Count detections
                results = yolo_model(frozen_frame, verbose=False)
                num_detections = len(results[0].boxes)
                print(f"[INFO] YOLO detected {num_detections} object(s)")
                
                if num_detections > 0:
                    # Process the first detection
                    box = results[0].boxes[0]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Ensure valid crop with 10% padding for better OCR
                    h, w = frozen_frame.shape[:2]
                    box_w, box_h = x2 - x1, y2 - y1
                    pad_x, pad_y = int(box_w * 0.1), int(box_h * 0.1)
                    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                    
                    if x2 > x1 and y2 > y1:
                        crop = frozen_frame[y1:y2, x1:x2]
                        print("[INFO] Running Post-OCR Pipeline on crop...")
                        
                        try:
                            analysis = pipeline.process(crop)
                            
                            # Pretty Print Results
                            print("\n" + "★" * 50)
                            print(f" VERDICT: {analysis['health']['verdict'].upper()}")
                            print("★" * 50)
                            
                            print("\n[NUTRIENTS]")
                            has_nutrients = False
                            for key, val in analysis['nutrients'].items():
                                if val is not None:
                                    print(f"  • {key}: {val}")
                                    has_nutrients = True
                            if not has_nutrients:
                                print("  (No specific values extraction successful)")
                            
                            if analysis['health']['warnings']:
                                print("\n[WARNINGS]")
                                for w in analysis['health']['warnings']:
                                    print(f"  ⚠️  {w}")
                                    
                            if analysis['health']['positives']:
                                print("\n[POSITIVES]")
                                for p in analysis['health']['positives']:
                                    print(f"  ✅ {p}")
                                    
                            print("\n" + "=" * 50 + "\n")
                            
                        except Exception as e:
                            print(f"[ERROR] Pipeline processing failed: {e}")
                            import traceback
                            traceback.print_exc()

        
        elif key == ord('r'):
            if is_frozen:
                # Return to live feed
                print("[INFO] Returning to live feed...")
                is_frozen = False
                frozen_frame = None
                yolo_result_frame = None
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Cleanup complete.")


if __name__ == "__main__":
    main()
