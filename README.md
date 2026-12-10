# Robust and Resource-Efficient Traffic Sign Recognition
## Using Lightweight Residual CNNs

Deep Learning Research Project

The LNM Institute of Information Technology, Jaipur

## Abstract
This project investigates lightweight residual CNNs for traffic sign recognition using GTSRB.

Seven trained models are evaluated under clean and synthetically corrupted conditions.

The study includes four ablation experiments, statistical analysis, computational efficiency, confidence calibration and Grad-CAM explainability.

## Key Results
| Metric | Proposed A0 Model |
|---|---:|
| Clean accuracy | 98.47% |
| Clean macro F1 | 97.93% |
| Corrupted accuracy | 88.00% |
| Corrupted macro F1 | 85.70% |
| Parameters | 312,907 |
| MACs | 49.12 million |
| Parameter reduction vs ResNet-18 | 97.20% |
| MAC reduction vs ResNet-18 | 91.16% |
| Checkpoint size | 1.218 MiB |

## Interactive Application
- Image upload and traffic sign classification
- Seven trained models
- Side-by-side model comparison
- Five corruption types with three severity levels
- Top-five class probabilities
- Dynamic Grad-CAM visualization
- CPU inference latency measurement
- Research results and ablation analysis

Public website: Pending Streamlit deployment.

## Dataset
German Traffic Sign Recognition Benchmark (GTSRB).

Dataset source:
https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

| Partition | Images |
|---|---:|
| Training | 31,349 |
| Validation | 7,830 |
| Official test | 12,630 |
| Classes | 43 |

A class-stratified, track-aware split was used.
One training track containing exact train-test duplicates was excluded.
The official test set remained unchanged.

Images were resized to 32 x 32 RGB and normalized using training-set statistics.

## Proposed Architecture
    Input: 32 x 32 x 3
        |
    Conv 3 x 3, 32 channels + BN + ReLU
        |
    Residual Stage 1: 32 channels
        |
    Residual Stage 2: 64 channels, stride 2
        |
    Residual Stage 3: 128 channels, stride 2
        |
    Global Average Pooling
        |
    Dropout (0.2)
        |
    Fully Connected: 128 -> 43
        |
    Class Logits

## Experimental Configurations
| Model | Description |
|---|---|
| Baseline | Conventional three-block CNN |
| A0 | Full proposed residual CNN |
| A1 | No residual connections |
| A2 | No batch normalization |
| A3 | No corruption augmentation |
| A4 | No global average pooling |
| ResNet-18 | Adapted ResNet-18 from scratch |

## Training Configuration
| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 64 |
| Maximum epochs | 30 |
| Loss | Cross-entropy |
| Early stopping patience | 5 |
| Scheduler | ReduceLROnPlateau |
| Selection metric | Validation macro F1 |
| Seed | 42 |

## Experimental Results

| Model | Parameters | MACs (M) | Clean Acc. | Clean F1 | Corrupted Acc. | Corrupted F1 |
|---|---:|---:|---:|---:|---:|---:|
| A0 Full Model | 312,907 | 49.12 | 98.47% | 97.93% | 88.00% | 85.70% |
| A1 No Residual | 302,283 | 48.08 | 98.23% | 96.36% | 88.77% | 85.56% |
| A2 No BatchNorm | 312,235 | 49.12 | 98.23% | 96.81% | 88.10% | 85.40% |
| A4 No GAP | 659,659 | 49.47 | 97.00% | 94.51% | 87.00% | 83.43% |
| ResNet-18 | 11,190,891 | 555.44 | 98.27% | 96.84% | 79.61% | 77.04% |
| A3 No Corruption | 312,907 | 49.12 | 98.43% | 97.09% | 78.55% | 75.93% |
| Baseline CNN | 99,019 | 10.33 | 95.21% | 91.68% | 68.41% | 63.29% |

A2 was selected using validation macro F1 before official test evaluation.

A0 is the original proposed model and achieved the highest observed clean and corrupted test macro F1.

A0 and ResNet-18 use different augmentation policies. Their comparison does not isolate architecture alone.

## Robustness Evaluation
- Motion blur
- Low light
- Gaussian noise
- Fog
- Occlusion

Each corruption has three severity levels.

Total corrupted predictions: 1,326,150.

All models received identical corrupted inputs for each evaluation condition.

## Ablation Studies

| Removed Component | Clean F1 Change (pp) | Corrupted F1 Change (pp) |
|---|---:|---:|
| Residual Connections | -1.571 | -0.137 |
| Batch Normalization | -1.118 | -0.295 |
| Corruption Augmentation | -0.846 | -9.770 |
| Global Average Pooling | -3.423 | -2.271 |

Changes are measured relative to A0.

A0 and A3 have identical architecture and initial weights.

Corruption-aware training improves mean corrupted macro F1 by 9.77 percentage points.

## Statistical Analysis
- 90 paired McNemar tests
- Holm multiple-testing correction
- 2,000 paired bootstrap repetitions
- Class-stratified image resampling
- Paired prediction error transitions
- Classwise robustness analysis
- Resource-performance Pareto analysis

Bootstrap intervals quantify test-image sampling uncertainty for accuracy, not training-seed variability.

## Explainability
Grad-CAM visualizations are generated for correct predictions, high-confidence errors and corrupted images.

Grad-CAM provides qualitative explanations, not causal proof of feature importance.

## Deployment Verification
| Verification | Result |
|---|---|
| Models verified | 7/7 |
| Classes covered | 43/43 |
| Predictions compared | 602 |
| Prediction agreement | 100% |
| Maximum probability difference | 0.00000292 |
| Corruption conditions verified | 15/15 |
| Grad-CAM tests passed | 14/14 |
| Nonzero Grad-CAM maps | 13/14 |
| Model weights unchanged | Yes |
| Checkpoint integrity | Passed |
| Streamlit tabs verified | 4/4 |

Verification was performed in an isolated CPU subprocess using the installed Colab dependencies.

Cloud dependency compatibility remains to be verified.

## Repository Structure
    app.py
    requirements.txt
    README.md
    .streamlit/
    models/
    checkpoints/
    configs/
    utils/
    results/
    figures/
    notebooks/

## Local Installation
Python 3.11 is recommended.

    git clone https://github.com/Dibbu-cell/Robust-Traffic-Sign-Recognition.git
    cd Robust-Traffic-Sign-Recognition
    python -m venv .venv

Activate the virtual environment and run:

    pip install -r requirements.txt
    streamlit run app.py

The application uses CPU inference without requiring CUDA or Google Drive.

## Reproducibility
The repository includes model definitions, training utilities, checkpoints, configurations and results.

The original research notebook and complete dataset preparation workflow are required for end-to-end training reproduction.

## Limitations
- Single training seed.
- Synthetic corruption evaluation.
- German traffic sign classification only.
- No full-scene traffic sign detection.
- Indian road generalization is not established.
- Grad-CAM is qualitative.
- Runtime depends on hardware and system load.
- Academic prototype, not a certified driving system.

## References
1. Stallkamp et al., German Traffic Sign Recognition Benchmark.
2. He et al., Deep Residual Learning for Image Recognition, 2016.
3. Selvaraju et al., Grad-CAM, 2017.
4. Hendrycks and Dietterich, Benchmarking Neural Network Robustness to Common Corruptions and Perturbations, 2019.



## Interactive Model Architecture Explorer

The Streamlit application includes an interactive
architecture explorer for all seven experimental models.

Features include:

- Descriptive model names and experiment identifiers.
- Network architecture and tensor dimension diagrams.
- Residual and projection shortcut visualization.
- Interactive stage and layer inspection.
- Actual PyTorch forward-hook tensor shape verification.
- Mathematical trainable parameter calculations.
- Architectural and training component comparison.
- Clean and corrupted performance comparison.
- Parameter, MAC and checkpoint-size comparison.

### Model identification

| ID | Model description |
|---|---|
| Baseline | Standard CNN |
| A0 | Full Lightweight Residual CNN |
| A1 | CNN Without Skip Connections |
| A2 | Residual CNN Without BatchNorm |
| A3 | Residual CNN With Standard Training |
| A4 | Residual CNN With Flatten Classifier |
| Reference | Adapted ResNet-18 |

A0 and A3 have identical network architectures.
Their difference is the training augmentation strategy.

A2 was selected using validation macro F1 before
official test evaluation. A0 achieved the highest
observed clean and mean corrupted test macro F1.

Architecture inspection uses a dummy forward pass
through the model definitions and does not modify
the trained checkpoints.

