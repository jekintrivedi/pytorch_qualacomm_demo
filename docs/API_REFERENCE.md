# API Reference

## Models

### EfficientCNN

Efficient CNN model for automotive applications.

```python
from models.cnn_model import EfficientCNN

model = EfficientCNN(num_classes=10)
output = model(input_tensor)
```

#### Methods

- `get_model_size()`: Returns number of parameters
- `get_flops_estimate(input_shape)`: Estimates FLOPs for given input shape

## Optimization

### ModelQuantizer

Apply quantization techniques to reduce model precision.

```python
from optimization.quantization import ModelQuantizer

quantizer = ModelQuantizer(model)
quantized_model = quantizer.post_training_quantization(calibration_loader)
```

### NeuralNetworkPruner

Apply pruning techniques to reduce model size.

```python
from optimization.pruning import NeuralNetworkPruner

pruner = NeuralNetworkPruner(model)
stats = pruner.magnitude_based_pruning(sparsity=0.3)
```

## Deployment

### QNNBackend

Deploy models on Qualcomm hardware.

```python
from deployment.qnn_deployment import QNNBackend

backend = QNNBackend(backend_type="htp")
backend.initialize_backend("model.onnx")
outputs = backend.inference(input_data)
```

### EmbeddedRuntime

Lightweight runtime for embedded inference.

```python
from deployment.embedded_runtime import EmbeddedRuntime

runtime = EmbeddedRuntime("model.onnx")
runtime.initialize()
outputs = runtime.inference(input_data)
```
