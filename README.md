# 📡 Edge AI Inference Engine

Optimized on-device ML inference with TensorRT, ONNX runtime, model quantization, and hardware acceleration for edge deployment.

## Features
- Dynamic & static quantization (INT8, FP16)
- Model compression (pruning, distillation)
- TensorRT optimization
- Latency benchmarking

## Quick Start
```python
from inference_engine import EdgeInferenceEngine

engine = EdgeInferenceEngine(model)
output = engine.infer(input_data)
stats = engine.benchmark((1, 3, 224, 224))
```

## Performance
- 3-5x speedup with quantization
- 50-70% model size reduction
- <10ms latency on edge devices

**Author**: Jahnavi Ravi
