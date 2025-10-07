#!/usr/bin/env python3
"""
Benchmarking script for model performance analysis.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import logging

from models.cnn_model import EfficientCNN
from deployment.performance_profiler import PerformanceProfiler
from utils.metrics import calculate_latency, calculate_throughput

def benchmark_model(model_path: str):
    """Benchmark model performance."""
    # Load model
    model = EfficientCNN(num_classes=10)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    logging.info(f"Loaded model from {model_path}")

    # Create profiler
    profiler = PerformanceProfiler()

    # Test input
    input_data = torch.randn(1, 3, 224, 224)

    # Benchmark inference
    def inference_func(data):
        with torch.no_grad():
            return model(data)

    benchmark_results = profiler.benchmark_inference(
        inference_func, 
        input_data, 
        num_iterations=100
    )

    logging.info("Benchmark Results:")
    logging.info(f"  Mean Latency: {benchmark_results['latency_statistics']['mean_ms']:.2f}ms")
    logging.info(f"  P95 Latency: {benchmark_results['latency_statistics']['p95_ms']:.2f}ms")
    logging.info(f"  Mean Throughput: {benchmark_results['throughput_statistics']['mean_fps']:.1f} FPS")

    # Calculate additional metrics
    latency_metrics = calculate_latency(model, input_data)
    throughput = calculate_throughput(model, input_data)

    logging.info(f"  Additional Throughput: {throughput:.1f} samples/sec")

    # Export results
    profiler.export_results("benchmark_results.json")
    logging.info("Benchmark completed!")

def main():
    """Main benchmark function."""
    logging.basicConfig(level=logging.INFO,
                       format='%(asctime)s - %(levelname)s - %(message)s')

    model_path = "models/best_model.pth"
    benchmark_model(model_path)

if __name__ == "__main__":
    main()
