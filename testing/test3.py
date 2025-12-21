""" Testing video folder and training loop together , 
    to ensure everything works as expected.
    To check if video data will be loaded into the model without issues.
    Currently using r3d_18 a video model to accept videos as [batch, channels, frames, height, width] instead of 
    [batch size, channels, height, width] for images.
 """

import os
import pickle
# PyTorch core
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from pipeline import train
from pipeline import VideoFolderCustom
from torchvision import datasets, models, transforms
from torch.utils.data import random_split, DataLoader
from torchvision.models.video import r3d_18


def main():
    # Section 1: Load Video Data
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    data_dir = r'D:\ml model\testing\dataset'  # Update to your video directory
    video_dataset = VideoFolderCustom(data_dir, transform=data_transforms) 

    # dataset = video_dataset.permute(1, 0, 2, 3) 
    # Define lengths for train/test
    train_ratio = 0.5
    train_len = int(len(video_dataset) * train_ratio)
    test_len = len(video_dataset) - train_len
    # Random split
    train_dataset, test_dataset = random_split(video_dataset, [train_len, test_len])
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=True, prefetch_factor=2)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True, prefetch_factor=2)

    # Section 2: Define Model
    model = r3d_18(pretrained=True)
     # Adjust classifier for number of classes

    # Section 3: Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

    # Section 4: Train the Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    num_epochs = 3
    train(model, train_loader,test_loader, optimizer, criterion, num_epochs,device)


if __name__ == "__main__":
    main()