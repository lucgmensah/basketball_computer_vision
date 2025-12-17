import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10
IMAGE_SIZE = (224, 224)  # Standard input size for CNNs
NUM_CLASSES = 2          # e.g., 0: Missed, 1: Made

# Video Processing
VIDEO_PATH = os.path.join(DATA_DIR, 'input_video.mp4')
CONFIDENCE_THRESHOLD = 0.7

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
