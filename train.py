"""
Vehicle Classification - Training Script
CNN with Transfer Learning (EfficientNet-B0)
Classes: Car, Truck, Bike, Bus, Ambulance
"""

import os
import sys
import json
import time
import copy
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import torchvision.models as models

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "dataset")
MODEL_PATH  = os.path.join(BASE_DIR, "vehicle_model.pth")
CLASSES_TXT = os.path.join(BASE_DIR, "classes.txt")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE    = 224
BATCH_SIZE  = 16
EPOCHS      = 25
LR          = 1e-4
WEIGHT_DECAY= 1e-4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ambulance class gets extra weight to boost recall
AMBULANCE_WEIGHT = 3.0

# ─── DATA TRANSFORMS ─────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# --- MODEL -------------------------------------------------------------------
def build_model(num_classes):
    """EfficientNet-B0 pretrained, custom head for our classes."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    # Full Fine-tuning: Backbone is NOT frozen
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )
    return model

# --- WEIGHTED LOSS (boost ambulance) -----------------------------------------
def get_class_weights(dataset, ambulance_weight=AMBULANCE_WEIGHT):
    class_counts = np.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        class_counts[label] += 1
    weights = 1.0 / (class_counts + 1e-6)
    # Find ambulance index
    for idx, cls in enumerate(dataset.classes):
        if "ambulance" in cls.lower():
            weights[idx] *= ambulance_weight
    weights = weights / weights.sum() * len(dataset.classes)
    return torch.FloatTensor(weights)

# --- TRAINING LOOP -----------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for i, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pct = (i + 1) / len(loader) * 100
        if (i + 1) % max(1, len(loader) // 10) == 0 or (i + 1) == len(loader):
            print(f"  Epoch [{epoch+1}/{total_epochs}] | {pct:5.1f}%  "
                  f"Loss: {running_loss/total:.4f}  Acc: {correct/total*100:.2f}%")
    print()
    return running_loss / total, correct / total

def evaluate(model, loader, criterion, classes):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / total
    accuracy = correct / total
    report = classification_report(all_labels, all_preds,
                                   target_names=classes, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, accuracy, report, cm, all_preds, all_labels

# --- PLOTS -------------------------------------------------------------------
def save_training_plots(train_losses, val_losses, train_accs, val_accs, classes, cm):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.patch.set_facecolor('#1a1a2e')

    colors = {'train': '#e94560', 'val': '#0f3460'}
    epoch_range = range(1, len(train_losses) + 1)

    # Loss
    ax = axes[0]
    ax.set_facecolor('#16213e')
    ax.plot(epoch_range, train_losses, color='#e94560', lw=2, label='Train Loss', marker='o', ms=4)
    ax.plot(epoch_range, val_losses,   color='#00b4d8', lw=2, label='Val Loss',   marker='s', ms=4)
    ax.set_title('Loss Curve', color='white', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', color='#aaa'); ax.set_ylabel('Loss', color='#aaa')
    ax.tick_params(colors='#aaa'); ax.legend(facecolor='#1a1a2e', labelcolor='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#444')

    # Accuracy
    ax = axes[1]
    ax.set_facecolor('#16213e')
    ax.plot(epoch_range, [a*100 for a in train_accs], color='#e94560', lw=2, label='Train Acc', marker='o', ms=4)
    ax.plot(epoch_range, [a*100 for a in val_accs],   color='#00b4d8', lw=2, label='Val Acc',   marker='s', ms=4)
    ax.set_title('Accuracy Curve', color='white', fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', color='#aaa'); ax.set_ylabel('Accuracy (%)', color='#aaa')
    ax.tick_params(colors='#aaa'); ax.legend(facecolor='#1a1a2e', labelcolor='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#444')

    # Confusion Matrix
    ax = axes[2]
    ax.set_facecolor('#16213e')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                ax=ax, cbar=True, linewidths=0.5)
    ax.set_title('Confusion Matrix', color='white', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted', color='#aaa'); ax.set_ylabel('Actual', color='#aaa')
    ax.tick_params(colors='#aaa')
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color('white')

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "training_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print(f"  [OK] Training plots saved -> {out_path}")

# --- MAIN --------------------------------------------------------------------
def main():
    print("=" * 65)
    print("  VEHICLE CLASSIFICATION - TRAINING")
    print(f"  Device : {DEVICE}")
    print(f"  Epochs : {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR}")
    print("=" * 65)

    # Datasets
    train_dir = os.path.join(DATA_DIR, "train")
    val_dir   = os.path.join(DATA_DIR, "val")

    if not os.path.isdir(train_dir):
        print(f"[ERROR] Training directory not found: {train_dir}")
        sys.exit(1)

    train_dataset = ImageFolder(train_dir, transform=train_transforms)
    val_dataset   = ImageFolder(val_dir,   transform=val_transforms)

    classes = train_dataset.classes
    print(f"\n  Classes ({len(classes)}): {classes}")
    print(f"  Train samples : {len(train_dataset)}")
    print(f"  Val samples   : {len(val_dataset)}\n")

    # Save class list
    with open(CLASSES_TXT, "w") as f:
        for c in classes:
            f.write(c + "\n")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False,  num_workers=0, pin_memory=True)

    # Model
    model = build_model(len(classes)).to(DEVICE)
    print(f"  Model: EfficientNet-B0 (pretrained) -> fine-tuned for {len(classes)} classes")

    # Loss with class weights
    class_weights = get_class_weights(train_dataset).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    # Optimizer + Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # Training
    best_val_acc  = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    print("\n--- Training -----------------------------------------------\n")
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch, EPOCHS)
        v_loss, v_acc, report, cm, _, _ = evaluate(model, val_loader, criterion, classes)
        scheduler.step()

        train_losses.append(t_loss); val_losses.append(v_loss)
        train_accs.append(t_acc);    val_accs.append(v_acc)

        amb_f1 = report.get("ambulance", report.get(classes[0], {})).get("f1-score", 0)
        print(f"  Val Acc: {v_acc*100:.2f}%  |  Ambulance F1: {amb_f1:.3f}  |  LR: {scheduler.get_last_lr()[0]:.2e}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save({
                "model_state_dict": best_model_wts,
                "classes": classes,
                "val_accuracy": best_val_acc,
                "epoch": epoch + 1,
                "img_size": IMG_SIZE,
            }, MODEL_PATH)
            print(f"  [BEST] Model saved (Val Acc: {best_val_acc*100:.2f}%)")
        print()

    # --- Final Evaluation --------------------------------------------
    print("\n--- Final Evaluation ---------------------------------------\n")
    model.load_state_dict(best_model_wts)
    _, final_acc, report, cm, all_preds, all_labels = evaluate(
        model, val_loader, criterion, classes)

    print(f"  Final Validation Accuracy : {final_acc*100:.2f}%\n")
    print("  Per-Class Metrics:")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("  " + "-" * 55)
    for cls in classes:
        row = report.get(cls, {})
        print(f"  {cls:<12} {row.get('precision',0):>10.3f} {row.get('recall',0):>10.3f} "
              f"{row.get('f1-score',0):>10.3f} {int(row.get('support',0)):>10}")
    print("  " + "-" * 55)
    macro = report.get("macro avg", {})
    print(f"  {'Macro Avg':<12} {macro.get('precision',0):>10.3f} {macro.get('recall',0):>10.3f} "
          f"{macro.get('f1-score',0):>10.3f}")

    # Save plots
    save_training_plots(train_losses, val_losses, train_accs, val_accs, classes, cm)

    # Save JSON summary
    summary = {
        "final_val_accuracy": round(final_acc * 100, 4),
        "best_val_accuracy":  round(best_val_acc * 100, 4),
        "per_class": {cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall":    round(report[cls]["recall"],    4),
            "f1":        round(report[cls]["f1-score"],  4),
        } for cls in classes if cls in report},
        "classes": classes,
    }
    with open(os.path.join(RESULTS_DIR, "evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  [OK] Model saved   -> {MODEL_PATH}")
    print(f"  [OK] Summary saved -> {os.path.join(RESULTS_DIR, 'evaluation_summary.json')}")
    print("\n  Training complete!")

if __name__ == "__main__":
    main()
