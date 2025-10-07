
"""
Performance metrics calculation utilities.
"""

import time
import numpy as np
import torch
from typing import Dict, List, Tuple, Any

def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Calculate classification accuracy."""
    correct = (predictions.argmax(dim=1) == targets).float()
    return correct.mean().item()

def calculate_latency(model: torch.nn.Module, input_data: torch.Tensor, 
                     iterations: int = 100) -> Dict[str, float]:
    """Calculate model inference latency."""
    model.eval()
    latencies = []

    with torch.no_grad():
        # Warmup
        for _ in range(10):
            model(input_data)

        # Measure latency
        for _ in range(iterations):
            start_time = time.perf_counter()
            model(input_data)
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms

    return {
        'mean_latency_ms': np.mean(latencies),
        'std_latency_ms': np.std(latencies),
        'min_latency_ms': np.min(latencies),
        'max_latency_ms': np.max(latencies),
        'p95_latency_ms': np.percentile(latencies, 95),
        'p99_latency_ms': np.percentile(latencies, 99)
    }

def calculate_throughput(model: torch.nn.Module, input_data: torch.Tensor,
                        duration_seconds: int = 10) -> float:
    """Calculate model throughput in samples per second."""
    model.eval()
    count = 0
    start_time = time.perf_counter()

    with torch.no_grad():
        while time.perf_counter() - start_time < duration_seconds:
            model(input_data)
            count += input_data.shape[0]  # Batch size

    total_time = time.perf_counter() - start_time
    return count / total_time

def calculate_model_size(model: torch.nn.Module) -> Dict[str, Any]:
    """Calculate model size metrics."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Estimate memory usage (parameters + gradients + optimizer state)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'size_mb': param_bytes / (1024 ** 2)
    }
