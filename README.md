# AFMAS: Adaptive Multi-Agent Fusion System for Gastric Cancer Classification

This repository contains the official implementation of the paper:
**"Adaptive Multi-Agent Fusion for Gastric Cancer Classification: Uncertainty Quantification and Theoretical Analysis"** (Submitted to *Biomedical Signal Processing and Control*, 2025).

## 🚀 Overview

AFMAS is a multi-agent ensemble system that leverages 6 heterogeneous Deep Learning agents to classify gastric lesions into **Early Gastric Cancer (EGC)**, **Moderately/Late-stage Gastric Cancer (MLGC)**, and **Non-Cancer**.

Key Features:
- **98.45% Accuracy** on internal clinical test set.
- **100% Specificity** on Non-Cancer cases (Zero false positives).
- **Uncertainty Quantification** using inter-agent disagreement entropy.
- **Explainable AI (XAI)** integration ready.

## 📂 Project Structure

```
AFMAS-2025/
├── models/
│   └── architectures.py   # Definitions for ResNet, DenseNet, EfficientNet, UNet, etc.
├── train.py               # Script to train individual agents
├── evaluate.py            # Script to evaluate the full ensemble
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Max-YUAN-22/AFMAS-2025.git
   cd AFMAS-2025
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Data Preparation

Due to patient privacy regulations, the original clinical dataset cannot be shared publicly. However, the code is compatible with any image classification dataset organized in the standard ImageFolder structure:

```
data/
├── train/
│   ├── EGC/
│   ├── MLGC/
│   └── Non_Cancer/
├── val/
│   ├── ...
└── test/
    ├── ...
```

## 🏃‍♂️ Usage

### 1. Train Agents
To train all agents sequentially (Screening, Detection, EGC-Expert, etc.):

```bash
python train.py --data_dir ./data --output_dir ./checkpoints --agent all --epochs 50
```

You can also train a specific agent:
```bash
python train.py --data_dir ./data --output_dir ./checkpoints --agent egc_expert
```

### 2. Evaluate Ensemble
Once all agents are trained, run the evaluation script to see the ensemble performance (Majority Voting):

```bash
python evaluate.py --data_dir ./data --model_dir ./checkpoints
```

## 📜 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{yuan2025afmas,
  title={Adaptive Multi-Agent Fusion for Gastric Cancer Classification: Uncertainty Quantification and Theoretical Analysis},
  author={Yuan, Max and [Co-authors]},
  journal={Biomedical Signal Processing and Control (Under Review)},
  year={2025}
}
```

## 📄 License

This project is licensed under the MIT License.
