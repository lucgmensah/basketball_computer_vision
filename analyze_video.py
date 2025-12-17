import cv2
import torch
from torchvision import transforms
import os
import numpy as np

from model import BasketballShotClassifier
import config

def analyze_video(video_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on: {device}")

    # 1. Load Model
    model = BasketballShotClassifier(num_classes=config.NUM_CLASSES).to(device)
    model_path = os.path.join(config.MODELS_DIR, 'shot_classifier.pth')
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Trained model loaded.")
    else:
        print("Warning: Trained model not found. Using random weights (results will be garbage).")
    
    model.eval()

    # 2. Setup Video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    # Preprocessing transform (must match training)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    shots_made = 0
    shots_attempted = 0
    frame_count = 0
    
    # 3. Processing Loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Optimization: Process every Nth frame (e.g., every 10 frames)
        if frame_count % 10 == 0:
            # Convert BGR (OpenCV) to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Prepare input
            input_tensor = transform(rgb_frame).unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probs, 1)
                
                # Logic: If model predicts 'Made' (Class 1) with high confidence
                # Note: Real logic needs to track the ball over time to avoid counting the same shot multiple times.
                if predicted.item() == 1 and confidence.item() > config.CONFIDENCE_THRESHOLD:
                    shots_made += 1
                    shots_attempted += 1
                    cv2.putText(frame, "MADE!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                
                # For this simple demo, we assume every detection is an attempt.
                # In reality, you'd detect 'attempts' separately from 'makes'.

        # Overlay Stats
        avg = (shots_made / shots_attempted * 100) if shots_attempted > 0 else 0
        stats_text = f"Made: {shots_made} | Avg: {avg:.1f}%"
        cv2.putText(frame, stats_text, (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Basketball Shot Analysis', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if not os.path.exists(config.VIDEO_PATH):
        print(f"Please place a video file at: {config.VIDEO_PATH}")
    else:
        analyze_video(config.VIDEO_PATH)
