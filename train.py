import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import os

from model import BasketballShotClassifier
from dataset import BasketballDataset
import config

def train_model():
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # 2. Data Preparation
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(), # Augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dir = os.path.join(config.DATA_DIR, 'train')
    
    # Create dummy directories if they don't exist to prevent crash on first run
    if not os.path.exists(train_dir):
        print(f"Creating data directories at {train_dir}...")
        os.makedirs(os.path.join(train_dir, 'made'), exist_ok=True)
        os.makedirs(os.path.join(train_dir, 'missed'), exist_ok=True)
        print("Please populate these folders with images.")
        return

    dataset = BasketballDataset(train_dir, transform=transform)
    
    if len(dataset) == 0:
        print("No images found in data/train/. Please add images to 'made' and 'missed' folders.")
        return

    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

    # 3. Model Setup
    model = BasketballShotClassifier(num_classes=config.NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0
        
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{config.EPOCHS}], Loss: {running_loss/len(dataloader):.4f}")

    # 5. Save Model
    save_path = os.path.join(config.MODELS_DIR, 'shot_classifier.pth')
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_model()
