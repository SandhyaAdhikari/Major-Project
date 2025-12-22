# src/evaluation.py

import os
import pickle
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
import seaborn as sns

def plot_results(pickle_path, save_dir="results"):
    """
    Load training/testing results from a pickle file and plot:
    1. Training & Test Accuracy
    2. Training & Test Loss
    3. ROC Curve
    4. Precision-Recall Curve
    5. Confusion Matrix (heatmap)

    Parameters:
    - pickle_path: str, path to output.pkl
    - save_dir: str, directory where plots will be saved (created if doesn't exist)
    """
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)

    # --- Load results from pickle ---
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    
    train_loss = data['train_loss']
    train_acc = data['train_acc']
    test_loss = data['test_loss']
    test_acc = data['test_acc']

    # Concatenate tensors for evaluation and flatten to 1D
    test_labels = torch.cat([t.flatten() for t in data['test_labels']]).numpy()
    test_predictions = torch.cat([t.flatten() for t in data['test_predictions']]).numpy()
    test_logits = torch.cat(data['test_logits'])

    # --- DEBUG: print shapes and first 10 values ---
    print("DEBUG: test_labels shape:", test_labels.shape, "first 10:", test_labels[:10])
    print("DEBUG: test_predictions shape:", test_predictions.shape, "first 10:", test_predictions[:10])

    # Convert logits to probabilities for class 1
    probs = F.softmax(test_logits, dim=1)[:, 1].numpy()

    # Epochs array
    epochs = np.arange(1, len(train_acc)+1)

    # --- 1. Training & Test Accuracy ---
    plt.figure(figsize=(8,6))
    plt.plot(epochs, train_acc, marker='o', label='Train Accuracy')
    plt.plot(epochs, test_acc, marker='s', label='Test Accuracy')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Test Accuracy")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "accuracy.png"))
    plt.show()

    # --- 2. Training & Test Loss ---
    plt.figure(figsize=(8,6))
    plt.plot(epochs, train_loss, marker='o', label='Train Loss')
    plt.plot(epochs, test_loss, marker='s', label='Test Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Test Loss")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "loss.png"))
    plt.show()

    # --- 3. ROC Curve ---
    fpr, tpr, _ = roc_curve(test_labels, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, color='darkorange', lw=3, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0,1], [0,1], color='navy', lw=2, linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "roc_curve.png"))
    plt.show()

    # --- 4. Precision-Recall Curve ---
    precision, recall, _ = precision_recall_curve(test_labels, probs)
    plt.figure(figsize=(8,6))
    plt.plot(recall, precision, color='green', lw=3, label="Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "precision_recall.png"))
    plt.show()

    # --- 5. Confusion Matrix ---
    cm = confusion_matrix(test_labels, test_predictions)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0,1], yticklabels=[0,1])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.show()
