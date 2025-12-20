#! testing trainval module
import os
import json
import pickle

# PyTorch core
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from trainval import train



# Torchvision
from torchvision import datasets, models, transforms

def main():
    # Section 1: Load Training Data
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    data_dir = r'D:\ml model\tt' 
    train_dataset = datasets.ImageFolder(os.path.join(data_dir), transform=data_transforms)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, prefetch_factor=2)
    class_names = train_dataset.classes

    # Section 2: Load Validation Data
    val_dir = r'D:\ml model\tt'  # Update to your validation directory
    val_dataset = datasets.ImageFolder(os.path.join(val_dir), transform=data_transforms)
    val_loader =  DataLoader(val_dataset, batch_size=32, num_workers=4, pin_memory=True, prefetch_factor=2)

    # Section 3: Define Model
    model = models.densenet121(weights='IMAGENET1K_V1')

    # Unfreeze only the last few layers for fine-tuning
    #for param in model.features[:-5].parameters():
    # param.requires_grad = False

        # Freeze most of the layers

        #! for better results 
    for param in model.features[:-5].parameters():
        param.requires_grad = False  # Freeze early layers

    # Unfreeze the last 5 layers in the convolutional part and the classifier
    for param in model.features[-5:].parameters():
        param.requires_grad = True  # Unfreeze last 5 convolutional layers

    for param in model.classifier.parameters():
        param.requires_grad = True  # Unfreeze classifier layers


    #model.classifier = nn.Linear(1024, 2)  # Binary classifier for real/fake

    #!to reduce overfitting
    model.classifier = nn.Sequential(
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.5),  # 50% dropout
        nn.Linear(512, 2)
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # Section 4: Define Loss, Optimizer, and Learning Rate Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    epochs = 3
    results=train(model,train_loader, val_loader,optimizer,criterion,epochs,device)
    print(results)


    with open("output.pkl", "wb") as f:
        pickle.dump(results, f)

if __name__ == "__main__":
    main()