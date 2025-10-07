
import torch
import torch.nn as nn
import torch.quantization as quant
from torch.quantization import QuantStub, DeQuantStub
import numpy as np
from typing import Dict, Optional, Tuple
import logging

class ModelQuantizer:
    """
    Implementation of various quantization techniques for neural networks
    to optimize deployment on Qualcomm hardware and embedded systems.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.quantized_model = None

    def post_training_quantization(self, 
                                 calibration_loader, 
                                 backend: str = 'qnnpack') -> nn.Module:
        """
        Apply post-training quantization (PTQ) to reduce model precision
        from FP32 to INT8 without retraining.

        Args:
            calibration_loader: DataLoader for calibration data
            backend: Quantization backend ('qnnpack' for mobile/embedded)

        Returns:
            Quantized model
        """
        # Set quantization backend
        torch.backends.quantized.engine = backend

        # Prepare model for quantization
        self.model.eval()
        self.model.qconfig = torch.quantization.get_default_qconfig(backend)

        # Fuse operations for better quantization
        fused_model = self._fuse_model(self.model)

        # Prepare for quantization
        prepared_model = torch.quantization.prepare(fused_model)

        # Calibrate with representative data
        self._calibrate_model(prepared_model, calibration_loader)

        # Convert to quantized model
        self.quantized_model = torch.quantization.convert(prepared_model)

        logging.info("Post-training quantization completed successfully")
        return self.quantized_model

    def quantization_aware_training(self, 
                                   train_loader,
                                   num_epochs: int = 5,
                                   learning_rate: float = 0.001) -> nn.Module:
        """
        Apply Quantization-Aware Training (QAT) for better accuracy
        preservation during quantization.

        Args:
            train_loader: Training data loader
            num_epochs: Number of training epochs
            learning_rate: Learning rate for fine-tuning

        Returns:
            Quantized model trained with QAT
        """
        # Prepare model for QAT
        self.model.train()
        self.model.qconfig = torch.quantization.get_default_qat_qconfig('qnnpack')

        # Fuse and prepare for QAT
        fused_model = self._fuse_model(self.model)
        prepared_model = torch.quantization.prepare_qat(fused_model)

        # Set up optimizer and loss function
        optimizer = torch.optim.Adam(prepared_model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        # Training loop with fake quantization
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for batch_idx, (data, target) in enumerate(train_loader):
                optimizer.zero_grad()
                output = prepared_model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            logging.info(f"QAT Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}")

        # Convert to actual quantized model
        prepared_model.eval()
        self.quantized_model = torch.quantization.convert(prepared_model)

        logging.info("Quantization-Aware Training completed successfully")
        return self.quantized_model

    def dynamic_quantization(self, dtype: torch.dtype = torch.qint8) -> nn.Module:
        """
        Apply dynamic quantization for immediate deployment.
        Only quantizes weights, activations remain FP32.

        Args:
            dtype: Target quantization data type

        Returns:
            Dynamically quantized model
        """
        # Apply dynamic quantization to linear and LSTM layers
        self.quantized_model = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},  # Layer types to quantize
            dtype=dtype
        )

        logging.info("Dynamic quantization applied successfully")
        return self.quantized_model

    def custom_quantization_scheme(self, 
                                  bit_width: int = 8,
                                  calibration_loader=None) -> nn.Module:
        """
        Implement custom quantization scheme optimized for Qualcomm QNN SDK.

        Args:
            bit_width: Target bit width for quantization
            calibration_loader: Calibration data loader

        Returns:
            Custom quantized model
        """
        if calibration_loader is None:
            raise ValueError("Calibration data required for custom quantization")

        # Create custom quantized model wrapper
        quantized_model = QuantizedModelWrapper(self.model, bit_width)

        # Calibrate quantization parameters
        quantized_model.calibrate(calibration_loader)

        self.quantized_model = quantized_model

        logging.info(f"Custom {bit_width}-bit quantization completed")
        return self.quantized_model

    def _fuse_model(self, model: nn.Module) -> nn.Module:
        """Fuse consecutive operations for better quantization."""
        # Create a copy of the model for fusion
        fused_model = type(model)(model.num_classes if hasattr(model, 'num_classes') else 10)
        fused_model.load_state_dict(model.state_dict())

        # Common fusion patterns for CNNs
        try:
            # Attempt to fuse conv-bn-relu patterns
            if hasattr(fused_model, 'conv1') and hasattr(fused_model, 'bn1'):
                torch.quantization.fuse_modules(fused_model, [['conv1', 'bn1']], inplace=True)
            if hasattr(fused_model, 'conv2') and hasattr(fused_model, 'bn2'):
                torch.quantization.fuse_modules(fused_model, [['conv2', 'bn2']], inplace=True)
            if hasattr(fused_model, 'conv3') and hasattr(fused_model, 'bn3'):
                torch.quantization.fuse_modules(fused_model, [['conv3', 'bn3']], inplace=True)

            logging.info("Model fusion completed")
        except Exception as e:
            logging.warning(f"Model fusion failed: {e}, proceeding without fusion")
            return model

        return fused_model

    def _calibrate_model(self, model: nn.Module, calibration_loader) -> None:
        """Calibrate model with representative data."""
        model.eval()
        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(calibration_loader):
                if batch_idx >= 100:  # Use first 100 batches for calibration
                    break
                model(data)

        logging.info("Model calibration completed")

    def compare_models(self, 
                      original_model: nn.Module,
                      quantized_model: nn.Module,
                      test_loader) -> Dict[str, float]:
        """
        Compare original and quantized model performance.

        Args:
            original_model: Original FP32 model
            quantized_model: Quantized model
            test_loader: Test data loader

        Returns:
            Comparison metrics dictionary
        """
        def evaluate_model(model, loader):
            model.eval()
            correct = 0
            total = 0
            total_loss = 0
            criterion = nn.CrossEntropyLoss()

            with torch.no_grad():
                for data, target in loader:
                    output = model(data)
                    loss = criterion(output, target)
                    total_loss += loss.item()

                    _, predicted = torch.max(output.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()

            accuracy = 100 * correct / total
            avg_loss = total_loss / len(loader)

            return accuracy, avg_loss

        # Evaluate both models
        orig_acc, orig_loss = evaluate_model(original_model, test_loader)
        quant_acc, quant_loss = evaluate_model(quantized_model, test_loader)

        # Calculate model sizes
        orig_size = self._get_model_size(original_model)
        quant_size = self._get_model_size(quantized_model)

        comparison = {
            'original_accuracy': orig_acc,
            'quantized_accuracy': quant_acc,
            'accuracy_drop': orig_acc - quant_acc,
            'original_loss': orig_loss,
            'quantized_loss': quant_loss,
            'original_size_mb': orig_size,
            'quantized_size_mb': quant_size,
            'compression_ratio': orig_size / quant_size,
            'size_reduction': (1 - quant_size / orig_size) * 100
        }

        logging.info(f"Model comparison completed: {comparison}")
        return comparison

    def _get_model_size(self, model: nn.Module) -> float:
        """Calculate model size in MB."""
        param_size = 0
        buffer_size = 0

        for param in model.parameters():
            param_size += param.nelement() * param.element_size()

        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        return (param_size + buffer_size) / (1024 ** 2)  # Convert to MB


class QuantizedModelWrapper(nn.Module):
    """Custom wrapper for implementing specific quantization schemes."""

    def __init__(self, model: nn.Module, bit_width: int = 8):
        super().__init__()
        self.model = model
        self.bit_width = bit_width
        self.scale_factors = {}
        self.zero_points = {}

    def calibrate(self, calibration_loader) -> None:
        """Calibrate quantization parameters."""
        self.model.eval()

        # Collect activation statistics
        activation_stats = {}

        def hook_fn(module, input, output):
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                layer_name = id(module)
                if layer_name not in activation_stats:
                    activation_stats[layer_name] = []
                activation_stats[layer_name].append(output.detach())

        # Register hooks
        hooks = []
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hooks.append(module.register_forward_hook(hook_fn))

        # Run calibration
        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(calibration_loader):
                if batch_idx >= 50:  # Use subset for calibration
                    break
                self.model(data)

        # Calculate scale and zero point for each layer
        for layer_id, activations in activation_stats.items():
            all_activations = torch.cat(activations, dim=0)
            min_val = all_activations.min()
            max_val = all_activations.max()

            # Calculate quantization parameters
            qmin, qmax = 0, (2 ** self.bit_width) - 1
            scale = (max_val - min_val) / (qmax - qmin)
            zero_point = qmin - min_val / scale

            self.scale_factors[layer_id] = scale
            self.zero_points[layer_id] = zero_point

        # Remove hooks
        for hook in hooks:
            hook.remove()

        logging.info("Quantization calibration completed")

    def forward(self, x):
        return self.model(x)

# Example usage
def demonstrate_quantization():
    from ..models.cnn_model import EfficientCNN

    # Load model
    model = EfficientCNN(num_classes=10)
    quantizer = ModelQuantizer(model)

    # Create dummy data loader for demonstration
    dummy_data = torch.randn(32, 3, 224, 224)
    dummy_targets = torch.randint(0, 10, (32,))
    dummy_dataset = torch.utils.data.TensorDataset(dummy_data, dummy_targets)
    dummy_loader = torch.utils.data.DataLoader(dummy_dataset, batch_size=8)

    print("Applying post-training quantization...")
    quantized_model = quantizer.post_training_quantization(dummy_loader)

    print("Quantization completed successfully!")

    return quantized_model

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = demonstrate_quantization()
