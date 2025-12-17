# Basketball Shot Classifier

A complete deep learning pipeline to classify basketball shots (Made vs. Missed) and calculate shooting averages from video footage.

## Project Structure

*   **`config.py`**: Centralized configuration for file paths, hyperparameters (learning rate, batch size), and video settings.
*   **`model.py`**: Defines the `BasketballShotClassifier`, a Convolutional Neural Network (CNN) built with PyTorch.
*   **`dataset.py`**: Custom PyTorch `Dataset` class to load and preprocess training images.
*   **`train.py`**: Script to train the model on your dataset and save the weights.
*   **`analyze_video.py`**: Inference script that uses OpenCV to read a video, apply the trained model, and overlay statistics.

## Setup & Installation

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Data Preparation**:
    The project expects the following directory structure. You need to populate the `train/made` and `train/missed` folders with images.

    ```text
    basketball_computer_vision/
    ├── data/
    │   ├── input_video.mp4      # The video you want to analyze
    │   └── train/
    │       ├── made/            # Add images of made shots here
    │       └── missed/          # Add images of missed shots here
    ```

## Usage

1.  **Train the Model**:
    ```bash
    python train.py
    ```
    This will train the CNN for the number of epochs defined in `config.py` and save the model to `models/shot_classifier.pth`.

2.  **Analyze Video**:
    ```bash
    python analyze_video.py
    ```
    This will load the trained model and process `data/input_video.mp4`, displaying the shooting percentage in real-time.