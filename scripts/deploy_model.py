#!/usr/bin/env python3
"""
Model deployment script for production environments.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import logging
from deployment.qnn_deployment import QNNModelDeployer
from deployment.embedded_runtime import AutomotiveRuntime

def deploy_model(model_path: str, backend_type: str = "htp"):
    """Deploy model to target platform."""
    logging.info(f"Deploying model: {model_path}")

    # Deploy to QNN
    deployer = QNNModelDeployer()
    backend = deployer.deploy_model(model_path, backend_type)

    # Benchmark performance
    metrics = backend.benchmark_performance((1, 3, 224, 224))
    logging.info(f"Performance metrics: {metrics}")

    # Create automotive runtime
    runtime = AutomotiveRuntime(model_path)
    if runtime.initialize():
        logging.info("Automotive runtime initialized successfully")

        # Run safety validation
        import numpy as np
        test_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
        result = runtime.safe_inference(test_input)

        logging.info(f"Safety inference result: {result['safety_status']}")
        logging.info(f"Processing time: {result['processing_time_ms']:.2f}ms")

        runtime.cleanup()

    backend.cleanup()
    logging.info("Deployment completed!")

def main():
    """Main deployment function."""
    logging.basicConfig(level=logging.INFO,
                       format='%(asctime)s - %(levelname)s - %(message)s')

    model_path = "models/optimized/model.onnx"
    deploy_model(model_path)

if __name__ == "__main__":
    main()
