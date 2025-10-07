
"""
Unit tests for ML model components.
"""

import unittest
import torch
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch

# Import modules to test
import sys
sys.path.append('..')
from models.cnn_model import EfficientCNN
from optimization.onnx_converter import ONNXModelConverter
from optimization.quantization import ModelQuantizer
from optimization.pruning import NeuralNetworkPruner

class ModelTests(unittest.TestCase):
    """Unit tests for neural network models."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = EfficientCNN(num_classes=10)
        self.input_shape = (1, 3, 224, 224)
        self.sample_input = torch.randn(self.input_shape)

    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsInstance(self.model, EfficientCNN)
        self.assertEqual(self.model.get_model_size(), sum(p.numel() for p in self.model.parameters()))

    def test_forward_pass(self):
        """Test forward pass with valid input."""
        output = self.model(self.sample_input)

        self.assertEqual(output.shape, (1, 10))
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())

    def test_model_size_calculation(self):
        """Test model size calculation."""
        model_size = self.model.get_model_size()

        self.assertIsInstance(model_size, int)
        self.assertGreater(model_size, 0)

    def test_flops_estimation(self):
        """Test FLOP estimation."""
        flops = self.model.get_flops_estimate(self.input_shape)

        self.assertIsInstance(flops, int)
        self.assertGreater(flops, 0)

    def test_different_input_sizes(self):
        """Test model with different input sizes."""
        input_sizes = [(1, 3, 128, 128), (1, 3, 256, 256), (2, 3, 224, 224)]

        for size in input_sizes:
            with self.subTest(size=size):
                test_input = torch.randn(size)
                output = self.model(test_input)
                self.assertEqual(output.shape[0], size[0])  # Batch size preserved
                self.assertEqual(output.shape[1], 10)       # Number of classes

    def test_model_eval_mode(self):
        """Test model behavior in eval mode."""
        self.model.eval()

        with torch.no_grad():
            output1 = self.model(self.sample_input)
            output2 = self.model(self.sample_input)

        # Outputs should be identical in eval mode
        self.assertTrue(torch.allclose(output1, output2, atol=1e-6))

    def test_model_train_mode(self):
        """Test model behavior in train mode."""
        self.model.train()

        # In train mode with dropout, outputs might differ slightly
        output1 = self.model(self.sample_input)
        output2 = self.model(self.sample_input)

        self.assertEqual(output1.shape, output2.shape)

class OptimizationTests(unittest.TestCase):
    """Unit tests for optimization modules."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = EfficientCNN(num_classes=10)
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_onnx_converter_initialization(self):
        """Test ONNX converter initialization."""
        converter = ONNXModelConverter(self.model)

        self.assertEqual(converter.device, "cpu")
        self.assertIsNotNone(converter.model)

    def test_quantizer_initialization(self):
        """Test quantizer initialization."""
        quantizer = ModelQuantizer(self.model)

        self.assertIsNotNone(quantizer.model)
        self.assertEqual(quantizer.quantized_model, None)

    def test_pruner_initialization(self):
        """Test pruner initialization."""
        pruner = NeuralNetworkPruner(self.model)

        self.assertIsNotNone(pruner.model)
        self.assertGreater(pruner.original_params, 0)

    def test_pruner_get_model_stats(self):
        """Test pruner model statistics."""
        pruner = NeuralNetworkPruner(self.model)
        stats = pruner.get_model_stats()

        self.assertIn('total_parameters', stats)
        self.assertIn('non_zero_parameters', stats)
        self.assertIn('overall_sparsity', stats)

        self.assertEqual(stats['total_parameters'], stats['non_zero_parameters'])
        self.assertEqual(stats['overall_sparsity'], 0.0)  # No pruning applied yet

    def test_magnitude_based_pruning(self):
        """Test magnitude-based pruning."""
        pruner = NeuralNetworkPruner(self.model)

        # Apply 30% pruning
        results = pruner.magnitude_based_pruning(sparsity=0.3)

        self.assertIn('overall_sparsity', results)
        self.assertIn('pruned_parameters', results)
        self.assertIn('layer_statistics', results)

        # Check that some pruning occurred
        self.assertGreater(results['overall_sparsity'], 0)
        self.assertGreater(results['pruned_parameters'], 0)

    @patch('torch.utils.data.DataLoader')
    def test_dynamic_quantization(self, mock_dataloader):
        """Test dynamic quantization."""
        quantizer = ModelQuantizer(self.model)

        # Apply dynamic quantization
        quantized_model = quantizer.dynamic_quantization()

        self.assertIsNotNone(quantized_model)
        # Quantized model should still be callable
        test_input = torch.randn(1, 3, 224, 224)
        output = quantized_model(test_input)
        self.assertEqual(output.shape, (1, 10))

class DeploymentTests(unittest.TestCase):
    """Unit tests for deployment components."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_qnn_backend_initialization(self):
        """Test QNN backend initialization."""
        from deployment.qnn_deployment import QNNBackend

        backend = QNNBackend(backend_type="cpu")

        self.assertEqual(backend.backend_type, "cpu")
        self.assertEqual(backend.device_id, 0)
        self.assertIsNotNone(backend.qnn_config)

    def test_performance_profiler_initialization(self):
        """Test performance profiler initialization."""
        from deployment.performance_profiler import PerformanceProfiler

        profiler = PerformanceProfiler()

        self.assertTrue(profiler.enable_detailed_profiling)
        self.assertEqual(len(profiler.operation_times), 0)

    def test_embedded_runtime_initialization(self):
        """Test embedded runtime initialization."""
        from deployment.embedded_runtime import EmbeddedRuntime

        runtime = EmbeddedRuntime("dummy_model.onnx")

        self.assertEqual(runtime.model_path, "dummy_model.onnx")
        self.assertFalse(runtime.is_initialized)

class UtilityTests(unittest.TestCase):
    """Unit tests for utility functions."""

    def test_data_loader_placeholder(self):
        """Placeholder test for data loader utilities."""
        # This would test actual data loading utilities when implemented
        self.assertTrue(True)

    def test_metrics_calculation_placeholder(self):
        """Placeholder test for metrics calculation."""
        # This would test actual metrics utilities when implemented
        self.assertTrue(True)

if __name__ == '__main__':
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test cases
    suite.addTest(loader.loadTestsFromTestCase(ModelTests))
    suite.addTest(loader.loadTestsFromTestCase(OptimizationTests))
    suite.addTest(loader.loadTestsFromTestCase(DeploymentTests))
    suite.addTest(loader.loadTestsFromTestCase(UtilityTests))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print(f"\nTest Results:")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")

    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
