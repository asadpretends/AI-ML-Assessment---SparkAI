import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
import argparse
from .config import Config
from .data import get_dataloaders
from .model import get_model

def evaluate_model(model_name):
    dataloaders, dataset_sizes, class_names = get_dataloaders()
    model = get_model(model_name, num_classes=len(class_names))
    
    # Load best model weights
    model_path = f"{model_name}_{Config.MODEL_SAVE_PATH}"
    if not os.path.exists(model_path):
        print(f"Model file {model_path} not found.")
        return

    model.load_state_dict(torch.load(model_path))
    model = model.to(Config.DEVICE)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    # Store failures for visualization: (input, label, pred, prob)
    failures = []
    
    print("Evaluating...")
    with torch.no_grad():
        for inputs, labels in dataloaders['val']:
            inputs = inputs.to(Config.DEVICE)
            labels = labels.to(Config.DEVICE)
            
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Collect failures
            for i in range(inputs.size(0)):
                if preds[i] != labels[i]:
                    failures.append((inputs[i].cpu(), labels[i].item(), preds[i].item(), probs[i][preds[i]].item()))
    
    # Metrics
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'{model_name}_confusion_matrix.png')
    print(f"Confusion matrix saved to {model_name}_confusion_matrix.png")
    
    # Visualize top failures
    if failures:
        failures.sort(key=lambda x: x[3], reverse=True) # Sort by confidence of wrong prediction
        top_failures = failures[:5]
        
        plt.figure(figsize=(15, 5))
        for idx, (img, label, pred, prob) in enumerate(top_failures):
            img = img.permute(1, 2, 0).numpy()
            # Unnormalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)
            
            plt.subplot(1, 5, idx+1)
            plt.imshow(img)
            plt.title(f"True: {class_names[label]}\nPred: {class_names[pred]}\nConf: {prob:.2f}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{model_name}_failures.png')
        print(f"Failure examples saved to {model_name}_failures.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet', choices=['simple', 'resnet'])
    args = parser.parse_args()
    
    evaluate_model(args.model)
