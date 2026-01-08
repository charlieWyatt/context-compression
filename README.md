# Context Compression for LLMs

A modular implementation of context compression for Large Language Models using student-teacher distillation, with Longformer as the backbone model.

## Overview

This system compresses long context sequences into shorter representations while maintaining semantic information, enabling:
- **10x-1000x compression ratios**
- **Faster inference and cheaper API calls**
- **Modular architecture for easy experimentation**
- **Production-ready implementation**

## Architecture

### Components

1. **Compression Models** (`models/compression/`)
   - `PoolingCompressor`: Token pooling (mean/max/learned)
   - `SparseCompressor`: Attention-based token selection

2. **Backbone Model** (`models/backbone/`)
   - `LongformerBackbone`: Longformer with compression adapters

3. **Training Pipeline** (`training/`)
   - Student-teacher distillation
   - Reconstruction loss
   - Configurable training loops

## Installation

```bash
pip install -e .
```

## Quick Start

### Training

1. Prepare your data in JSONL format:
```json
{"prompt": "Context text here...", "output": "Expected output..."}
```

2. Configure training in `config/model_config.yaml`

3. Run training:
```bash
python examples/train_compressor.py --config config/model_config.yaml --data-dir ./data
```

### Inference

```python
from examples.inference_example import CompressionInference

# Load trained model
inference = CompressionInference("./outputs/final")

# Compress context
result = inference.compress_context("Your long context text here...")
print(f"Compression ratio: {result['compression_ratio']:.2f}x")

# Generate with compressed context
response = inference.generate_with_compression(
    context="Long document...",
    prompt="What is the summary?"
)
```

## Configuration

Edit `config/model_config.yaml` to customize:
- Compression ratio (default: 10x)
- Compression method (pooling/sparse)
- Training hyperparameters
- Loss weights

## Model Architecture Details

### Compression Methods

**Pooling Compression:**
- Groups tokens into chunks
- Applies pooling (mean/max/learned weights)
- Optional learned projections

**Sparse Selection:**
- Computes importance scores via attention
- Selects top-k tokens
- Differentiable selection with Gumbel-Softmax

### Training Strategy

1. **Pre-training**: Compressor learns reconstruction
2. **Distillation**: Student mimics teacher outputs
3. **Joint Fine-tuning**: End-to-end optimization

## Performance

Expected compression ratios and quality:
- **10x compression**: ~95% performance retention
- **100x compression**: ~85% performance retention  
- **1000x compression**: ~70% performance retention

## Future Improvements

- Support for additional backbones (LLaMA, GPT)
- Continuous token representations
- Cross-attention compression
- Hierarchical compression for ultra-long contexts

## Citation

If you use this code in your research, please cite:
```
@software{context_compression,
  title = {Context Compression for LLMs},
  author = {Charlie Wyatt},
  year = {2024}
}
```