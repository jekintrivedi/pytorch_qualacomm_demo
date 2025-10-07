#!/usr/bin/env python3
"""
Model training script for automotive AI models.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm

from models.cnn_model import EfficientCNN
from utils.data_loader import AutomotiveDataset
from utils.metrics import calculate_accuracy

def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001):
    """Train the model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for batch_idx, (data, target) in enumerate(train_pbar):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += calculate_accuracy(output, target) * len(data)
            train_total += len(data)

            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{train_correct/train_total:.4f}'
            })

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)

                val_loss += loss.item()
                val_correct += calculate_accuracy(output, target) * len(data)
                val_total += len(data)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total

        scheduler.step()

        logging.info(f'Epoch {epoch+1}/{num_epochs}:')
        logging.info(f'  Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}')
        logging.info(f'  Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}')

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'models/best_model.pth')
            logging.info(f'  New best model saved (Val Acc: {best_val_acc:.4f})')

    return model

def main():
    """Main training function."""
    logging.basicConfig(level=logging.INFO, 
                       format='%(asctime)s - %(levelname)s - %(message)s')

    # Create model
    model = EfficientCNN(num_classes=10)
    logging.info(f"Created model with {model.get_model_size():,} parameters")

    # Create datasets (placeholder)
    train_dataset = AutomotiveDataset("data/train")
    val_dataset = AutomotiveDataset("data/val")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    # Train model
    os.makedirs('models', exist_ok=True)
    trained_model = train_model(model, train_loader, val_loader, num_epochs=10)

    # Save final model
    torch.save(trained_model.state_dict(), 'models/final_model.pth')
    logging.info("Training completed!")

if __name__ == "__main__":
    main()
