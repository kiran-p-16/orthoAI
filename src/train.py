import os
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support

from src.dataset import get_dataloaders
from src.model import OrthoAIModel, save_model
from src import CLASS_NAMES

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Trains the model for one epoch.

    Args:
        model (nn.Module): The PyTorch model to train.
        dataloader (DataLoader): DataLoader for training data.
        criterion (nn.Module): Loss function.
        optimizer (optim.Optimizer): Optimizer.
        device (torch.device): Device to use for training.

    Returns:
        tuple: (avg_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

def validate(model, dataloader, criterion, device):
    """
    Validates the model on the validation dataset.

    Args:
        model (nn.Module): The PyTorch model.
        dataloader (DataLoader): DataLoader for validation data.
        criterion (nn.Module): Loss function.
        device (torch.device): Device to use for validation.

    Returns:
        tuple: (avg_loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

def evaluate_model(model, dataloader, device, class_names):
    """
    Evaluates the model and computes detailed metrics.

    Args:
        model (nn.Module): The PyTorch model.
        dataloader (DataLoader): DataLoader for the dataset to evaluate.
        device (torch.device): Device to use.
        class_names (list): List of class name strings.

    Returns:
        dict: A dictionary containing confusion_matrix, classification_report,
              per_class_accuracy, precision, recall, and f1 scores.
    """
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    cr = classification_report(all_labels, all_preds, target_names=class_names, labels=list(range(len(class_names))), output_dict=False, zero_division=0)
    cr_dict = classification_report(all_labels, all_preds, target_names=class_names, labels=list(range(len(class_names))), output_dict=True, zero_division=0)
    
    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_preds, labels=list(range(len(class_names))), zero_division=0)
    
    per_class_acc = {}
    for i, name in enumerate(class_names):
        # Accuracy for class i is cm[i,i] / sum(cm[i,:])
        if np.sum(cm[i, :]) > 0:
            per_class_acc[name] = float(cm[i, i] / np.sum(cm[i, :]))
        else:
            per_class_acc[name] = 0.0

    print("Classification Report:")
    print(cr)
    
    results = {
        'confusion_matrix': cm.tolist(),
        'classification_report': cr_dict,
        'per_class_accuracy': per_class_acc,
        'precision': precision.tolist(),
        'recall': recall.tolist(),
        'f1': f1.tolist()
    }
    return results

def main():
    parser = argparse.ArgumentParser(description="Train OrthoAI Model")
    parser.add_argument('--data_dir', type=str, default='data', help='Directory containing the dataset')
    parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training and validation')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='models', help='Directory to save output models and metrics')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of dataloader workers')
    parser.add_argument('--freeze_early', action='store_true', default=True, help='Freeze early backbone layers for faster training')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("Loading data...")
    train_loader, val_loader = get_dataloaders(args.data_dir, args.batch_size, args.num_workers)
    
    print("Initializing model...")
    model = OrthoAIModel(num_classes=len(CLASS_NAMES), pretrained=True)
    
    if args.freeze_early:
        print("Freezing early layers (conv1, bn1, layer1, layer2) for efficient CPU fine-tuning...")
        for p in model.backbone.conv1.parameters():
            p.requires_grad = False
        for p in model.backbone.bn1.parameters():
            p.requires_grad = False
        for p in model.backbone.layer1.parameters():
            p.requires_grad = False
        for p in model.backbone.layer2.parameters():
            p.requires_grad = False
            
    model = model.to(device)
    
    # Calculate inverse frequency class weights to balance dataset
    class_counts = [0] * len(CLASS_NAMES)
    for _, label in train_loader.dataset.samples:
        class_counts[label] += 1
    total_samples = len(train_loader.dataset)
    class_weights = torch.FloatTensor([
        total_samples / (len(CLASS_NAMES) * max(count, 1))
        for count in class_counts
    ]).to(device)
    weights_dict = {CLASS_NAMES[i]: round(float(class_weights[i]), 3) for i in range(len(CLASS_NAMES))}
    print(f"Dataset counts: {dict(zip(CLASS_NAMES, class_counts))}")
    print(f"Balanced class weights: {weights_dict}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    best_val_acc = 0.0
    best_model_path = os.path.join(args.output_dir, 'best_model.pth')
    
    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        start_time = time.time()
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        epoch_time = time.time() - start_time
        current_lr = scheduler.get_last_lr()[0]
        
        print(f"Epoch {epoch+1:02d}/{args.epochs:02d} [{epoch_time:.1f}s] (lr={current_lr:.6f}) - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  [BEST] New best model achieved! Val Acc: {best_val_acc*100:.2f}%. Saving...")
            save_model(model, best_model_path, epoch=epoch + 1, accuracy=best_val_acc)
            
    print("\nTraining complete. Evaluating best model on validation set...")
    # Load best model for evaluation
    from src.model import load_model
    model = load_model(best_model_path, device=device, num_classes=len(CLASS_NAMES))
    
    results = evaluate_model(model, val_loader, device, CLASS_NAMES)
    
    metrics_path = os.path.join(args.output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Evaluation metrics saved to {metrics_path}")

if __name__ == '__main__':
    main()
