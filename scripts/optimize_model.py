#!/usr/bin/env python3
"""
Model optimization script for embedded deployment.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import logging

from models.cnn_model import EfficientCNN
from optimization.onnx_converter import ONNXModelConverter
from optimization.quantization import ModelQuantizer
from optimization.pruning import NeuralNetworkPruner
from utils.data_loader import AutomotiveDataset

def optimize_model(model_path: str, output_dir: str):
    """Optimize model for deployment."""
    # Load trained model
    model = EfficientCNN(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    logging.info(f"Loaded model from {model_path}")

    # 1. Convert to ONNX
    onnx_converter = ONNXModelConverter(model)
    onnx_path = onnx_converter.convert_to_onnx(
        input_shape=(1, 3, 224, 224),
        output_path=os.path.join(output_dir, "model.onnx")
    )
    logging.info(f"Converted to ONNX: {onnx_path}")

    # 2. Apply pruning
    pruner = NeuralNetworkPruner(model)
    pruning_stats = pruner.magnitude_based_pruning(sparsity=0.3)
    logging.info(f"Applied pruning: {pruning_stats['overall_sparsity']:.2%} sparsity")

    # 3. Apply quantization
    quantizer = ModelQuantizer(model)
    # Create dummy calibration data
    dummy_data = torch.randn(32, 3, 224, 224)
    dummy_targets = torch.randint(0, 10, (32,))
    dummy_dataset = torch.utils.data.TensorDataset(dummy_data, dummy_targets)
    dummy_loader = torch.utils.data.DataLoader(dummy_dataset, batch_size=8)

    quantized_model = quantizer.post_training_quantization(dummy_loader)
    logging.info("Applied quantization")

    # 4. Save optimized models
    torch.save(model.state_dict(), os.path.join(output_dir, "pruned_model.pth"))
    logging.info("Optimization completed!")

def main():
    """Main optimization function."""
    logging.basicConfig(level=logging.INFO,
                       format='%(asctime)s - %(levelname)s - %(message)s')

    model_path = "models/best_model.pth"
    output_dir = "models/optimized"

    os.makedirs(output_dir, exist_ok=True)
    optimize_model(model_path, output_dir)

if __name__ == "__main__":
    main()
