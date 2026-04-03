# FDConv-MALA-HyperACE for Document Layout Analysis

This repository contains the implementation of our proposed modules for document layout analysis, built upon [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO).

## Overview

We propose three lightweight plug-and-play modules for document layout analysis:

1. **FDConv (Frequency Decomposition Convolution)** - Decomposes features into multiple frequency bands with specialized multi-scale convolutions
2. **MALA (Multi-scale Adaptive Linear Attention)** - Captures long-range dependencies with O(n) complexity
3. **HyperACE (Hypergraph-based Adaptive Correlation Enhancement)** - Models complex cross-scale correlations through hypergraph attention

## Installation

```bash
conda create -n doclayout_yolo python=3.10
conda activate doclayout_yolo
pip install -e .
```

## Usage

### Training

```bash
python train.py --data path/to/dataset.yaml --model yolov10m.pt --epochs 80 --imgsz 640
```

### Inference

```bash
python val.py --data path/to/dataset.yaml --weights path/to/model.pt --imgsz 640
```

## Performance

On D4LA dataset:

| Configuration | mAP@0.5-0.95 | Parameters | Speed |
|:--:|:--:|:--:|:--:|
| Baseline (YOLOv10) | 58.45% | 25.0M | 24.9 ms |
| + FDConv | 60.85% | 26.0M | 26.2 ms |
| + MALA | 60.00% | 25.2M | 25.3 ms |
| + HyperACE | 59.50% | 25.3M | 25.6 ms |
| **Full Model** | **64.80%** | **26.0M** | **26.5 ms** |

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{yourpaper2026,
  title={Enhancing Document Layout Analysis through Frequency Decomposition Convolution and Multi-scale Adaptive Linear Attention},
  author={Anonymous Authors},
  year={2026},
  conference={ICIC 2026}
}
```

## License

This project is based on [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) and follows its license.