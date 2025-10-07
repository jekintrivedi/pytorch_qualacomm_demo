
import torch
import onnx
import onnxruntime as ort
import numpy as np
from typing import Tuple, Dict, Optional
import logging

class ONNXModelConverter:
    """
    Utility class for converting PyTorch models to ONNX format
    and optimizing them for deployment on Qualcomm hardware.
    """

    def __init__(self, model: torch.nn.Module, device: str = "cpu"):
        self.model = model.eval()  # Set to evaluation mode
        self.device = device
        self.onnx_model = None
        self.optimized_model = None

    def convert_to_onnx(self, 
                       input_shape: Tuple[int, ...], 
                       output_path: str,
                       dynamic_axes: Optional[Dict] = None) -> str:
        """
        Convert PyTorch model to ONNX format.

        Args:
            input_shape: Shape of input tensor (batch_size, channels, height, width)
            output_path: Path to save ONNX model
            dynamic_axes: Dynamic axes for variable input sizes

        Returns:
            Path to saved ONNX model
        """
        # Create dummy input
        dummy_input = torch.randn(input_shape, device=self.device)

        # Default dynamic axes for batch size flexibility
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }

        try:
            # Export to ONNX
            torch.onnx.export(
                self.model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=11,  # Compatible with QNN SDK
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes=dynamic_axes,
                verbose=False
            )

            # Verify the model
            onnx_model = onnx.load(output_path)
            onnx.checker.check_model(onnx_model)

            logging.info(f"Successfully converted model to ONNX: {output_path}")
            return output_path

        except Exception as e:
            logging.error(f"ONNX conversion failed: {str(e)}")
            raise

    def optimize_for_inference(self, onnx_path: str, optimized_path: str) -> str:
        """
        Optimize ONNX model for inference on embedded devices.

        Args:
            onnx_path: Path to original ONNX model
            optimized_path: Path to save optimized model

        Returns:
            Path to optimized ONNX model
        """
        try:
            # Create optimization session
            sess_options = ort.SessionOptions()
            sess_options.optimized_model_filepath = optimized_path
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            # Load and optimize
            session = ort.InferenceSession(onnx_path, sess_options)

            logging.info(f"Model optimized and saved to: {optimized_path}")
            return optimized_path

        except Exception as e:
            logging.error(f"ONNX optimization failed: {str(e)}")
            raise

    def benchmark_inference(self, onnx_path: str, input_shape: Tuple[int, ...], 
                          iterations: int = 100) -> Dict[str, float]:
        """
        Benchmark ONNX model inference performance.

        Args:
            onnx_path: Path to ONNX model
            input_shape: Input tensor shape
            iterations: Number of inference iterations

        Returns:
            Performance metrics dictionary
        """
        import time

        # Create inference session
        session = ort.InferenceSession(onnx_path)

        # Prepare input
        input_name = session.get_inputs()[0].name
        dummy_input = np.random.randn(*input_shape).astype(np.float32)

        # Warmup
        for _ in range(10):
            session.run(None, {input_name: dummy_input})

        # Benchmark
        start_time = time.time()
        for _ in range(iterations):
            output = session.run(None, {input_name: dummy_input})
        end_time = time.time()

        # Calculate metrics
        total_time = end_time - start_time
        avg_latency = (total_time / iterations) * 1000  # ms
        throughput = iterations / total_time  # inferences per second

        metrics = {
            'average_latency_ms': avg_latency,
            'throughput_fps': throughput,
            'total_time_s': total_time,
            'iterations': iterations
        }

        logging.info(f"Benchmark results: {metrics}")
        return metrics

# Example usage
def convert_and_optimize_model():
    from ..models.cnn_model import EfficientCNN

    # Load trained PyTorch model
    model = EfficientCNN(num_classes=10)

    # Initialize converter
    converter = ONNXModelConverter(model)

    # Convert to ONNX
    input_shape = (1, 3, 224, 224)  # Batch size 1, RGB image 224x224
    onnx_path = converter.convert_to_onnx(
        input_shape=input_shape,
        output_path="model.onnx"
    )

    # Optimize for inference
    optimized_path = converter.optimize_for_inference(
        onnx_path=onnx_path,
        optimized_path="model_optimized.onnx"
    )

    # Benchmark performance
    metrics = converter.benchmark_inference(optimized_path, input_shape)

    return optimized_path, metrics

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model_path, performance = convert_and_optimize_model()
    print(f"Optimized model saved to: {model_path}")
    print(f"Performance metrics: {performance}")
