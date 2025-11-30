import os
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

from models.architectures import create_agent_model

AGENTS = ['screening', 'detection', 'egc_expert', 'mlgc_expert', 'segmentation', 'adversarial']

def evaluate_ensemble(data_dir, model_dir, device='cuda'):
    print(f"\n{'='*60}")
    print(f"🧪 Starting Evaluation on Test Set")
    print(f"{'='*60}")
    
    # 1. Load Data
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_path = os.path.join(data_dir, 'test')
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data not found at {test_path}")
        
    test_dataset = ImageFolder(test_path, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    classes = test_dataset.classes
    
    print(f"📊 Loaded {len(test_dataset)} test images.")
    
    # 2. Load All Models
    models = {}
    for agent in AGENTS:
        model_path = os.path.join(model_dir, f"{agent}_best.pth")
        if not os.path.exists(model_path):
            print(f"⚠️ Warning: Model for {agent} not found at {model_path}. Skipping.")
            continue
            
        model = create_agent_model(agent, num_classes=len(classes), pretrained=False)
        
        # Load checkpoint (handle dictionary vs state_dict)
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        
        # Clean keys if necessary
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
            
        # DenseNet fix specific
        if agent == 'egc_expert' and 'classifier.1.weight' in new_state_dict:
             new_state_dict['classifier.weight'] = new_state_dict.pop('classifier.1.weight')
             new_state_dict['classifier.bias'] = new_state_dict.pop('classifier.1.bias')

        model.load_state_dict(new_state_dict, strict=False)
        model.to(device)
        model.eval()
        models[agent] = model
        print(f"✅ Loaded {agent}")
        
    if not models:
        print("❌ No models loaded. Exiting.")
        return

    # 3. Run Inference
    all_preds = []
    all_labels = []
    
    print("⚡ Running Inference...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            
            # Collect votes from all agents
            batch_votes = []
            for name, model in models.items():
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                batch_votes.append(preds.cpu().numpy())
            
            # Majority Voting Fusion
            batch_votes = np.array(batch_votes).T # [Batch, Num_Agents]
            
            final_preds = []
            for sample_votes in batch_votes:
                counts = np.bincount(sample_votes, minlength=len(classes))
                final_preds.append(np.argmax(counts))
            
            all_preds.extend(final_preds)
            all_labels.extend(labels.numpy())
            
    # 4. Metrics
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    
    print("\n" + "="*40)
    print(f"🎉 FINAL ENSEMBLE ACCURACY: {acc*100:.2f}%")
    print("="*40)
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes))
    
    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Ensemble Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("📁 Confusion matrix saved to confusion_matrix.png")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Path to processed data')
    parser.add_argument('--model_dir', type=str, default='./checkpoints', help='Path to trained models')
    args = parser.parse_args()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    evaluate_ensemble(args.data_dir, args.model_dir, device)
