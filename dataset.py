import torch
from torch.utils.data import Dataset
import cv2
import os
import glob

class BasketballDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir (string): Path to directory containing class folders.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.classes = ['missed', 'made'] # 0: missed, 1: made
        
        # Load file paths
        for label_idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                img_files = glob.glob(os.path.join(class_dir, "*.jpg"))
                # Add png support if needed
                img_files.extend(glob.glob(os.path.join(class_dir, "*.png")))
                
                self.image_paths.extend(img_files)
                self.labels.extend([label_idx] * len(img_files))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Read image using OpenCV
        image = cv2.imread(img_path)
        if image is None:
            # Handle corrupt images or return a zero tensor
            return torch.zeros((3, 224, 224)), self.labels[idx]
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)
        
        return image, label
