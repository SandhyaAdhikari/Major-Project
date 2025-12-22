# src/evaluation.py

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
import seaborn as sns


def plot_results(results, save_dir="results"):
    """
    Plot evaluation metrics from a results dictionary.

    Expected keys in results:
    - train_loss
    - train_acc
    - test_loss
    - test_acc
    - test_labels (list of tensors)
    - test_predictions (list of tensors)
    - test_logits (list of tensors)

    Parameters:
    - results: dict (output of train())
    - save_dir: directory to save plots
    """

    os.makedirs(save_dir, exist_ok=True)

    # ---- Extract values ----
    train_loss = results["train_loss"]
    train_acc = results["train_acc"]
    test_loss = results["test_loss"]
    test_acc = results["test_acc"]

    # ---- Flatten + convert tensors ----
    test_labels = torch.cat(
        [t.flatten() for t in results["test_labels"]]
    ).cpu().numpy().astype(int)

    test_predictions = torch.cat(
        [t.flatten() for t in results["test_predictions"]]
    ).cpu().numpy().astype(int)

    test_logits = torch.cat(results["test_logits"])

    # ---- DEBUG (keep this, it's useful) ----
    print("DEBUG test_labels:", test_labels.shape, test_labels[:10])
    print("DEBUG test_predictions:", test_predictions.shape, test_predictions[:10])

    # ---- Probabilities for ROC / PR ----
    probs = F.softmax(test_logits, dim=1)[:, 1].cpu().numpy()

    epochs = np.arange(1, len(train_acc) + 1)

    # ===============================
    # 1. Accuracy Curve
    # ===============================
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_acc, marker="o", label="Train Accuracy")
    plt.plot(epochs, test_acc, marker="s", label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Test Accuracy")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "accuracy.png"))
    plt.show()

    # ===============================
    # 2. Loss Curve
    # ===============================
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, test_loss, marker="s", label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Test Loss")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "loss.png"))
    plt.show()

    # ===============================
    # 3. ROC Curve
    # ===============================
    fpr, tpr, _ = roc_curve(test_labels, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=3, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "roc_curve.png"))
    plt.show()

    # ===============================
    # 4. Precision-Recall Curve
    # ===============================
    precision, recall, _ = precision_recall_curve(test_labels, probs)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, lw=3)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "precision_recall.png"))
    plt.show()

    # ===============================
    # 5. Confusion Matrix (COUNTS ONLY)
    # ===============================
    cm = confusion_matrix(test_labels, test_predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.show()
