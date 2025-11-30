import os
import time
import copy
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from models.architectures import create_agent_model

# --- Configuration ---
AGENTS = [
    'screening', 'detection', 'egc_expert', 'mlgc_expert', 'segmentation', 'adversarial'
]

def train_agent(agent_type, data_dir, output_dir, epochs=50, batch_size=32, lr=1e-4, device='cuda'):
    print(f"\n{'='*60}")
    print(f"🚀 Starting Training for Agent: {agent_type.upper()}")
    print(f"{'='*60}")
    
    # 1. Data Preparation
    # Standard ImageNet normalization
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_path = os.path.join(data_dir, 'train')
    val_path = os.path.join(data_dir, 'val')
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found at {train_path}")

    train_dataset = ImageFolder(train_path, transform=transform)
    val_dataset = ImageFolder(val_path, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"📊 Data Loaded: Train={{len(train_dataset)}}, Val={{len(val_dataset)}}")
    print(f"   Classes: {train_dataset.classes}")

    # 2. Model Setup
    model = create_agent_model(agent_type, num_classes=len(train_dataset.classes), pretrained=True)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    # 3. Training Loop
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(epochs):
        # Train
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += inputs.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct.double() / len(train_dataset)
        
        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)
                val_total += inputs.size(0)
        
        val_epoch_loss = val_loss / len(val_dataset)
        val_epoch_acc = val_correct.double() / len(val_dataset)
        
        print(f"Epoch {epoch+1}: Train Loss={{epoch_loss:.4f}} Acc={{epoch_acc:.4f}} | Val Loss={{val_epoch_loss:.4f}} Acc={{val_epoch_acc:.4f}}")
        
        scheduler.step(val_epoch_acc)
        
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            save_path = os.path.join(output_dir, f"{agent_type}_best.pth")
            torch.save({'state_dict': best_model_wts, 'acc': best_acc}, save_path)
            print(f"   ✅ New best model saved to {save_path}")

    print(f"🏁 Training Complete for {agent_type}. Best Val Acc: {best_acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train AFMAS Agents')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to processed data (train/val folders)')
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Directory to save models')
    parser.add_argument('--agent', type=str, default='all', choices=AGENTS + ['all'], help='Specific agent to train')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    
    args = parser.parse_args()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    agents_to_train = AGENTS if args.agent == 'all' else [args.agent]
    
    for agent in agents_to_train:
        train_agent(agent, args.data_dir, args.output_dir, args.epochs, args.batch_size, device=device)
