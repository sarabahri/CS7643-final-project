# ResNet-32 CIFAR-10 Hyperparameter Optimization

Training ResNet-32 on CIFAR-10 with systematic hyperparameter search.

## Quick Start

```bash
# Run all 4 experiments (skips already completed ones)
python train_resnet32.py
```

## Project Structure

```
final-project/
├── train_resnet32.py           # Main training script
├── models/
│   └── resnet32.py            # ResNet-32 architecture
├── utils/
│   └── cifar10_dataset.py     # Data loading
├── experiments/               # Results (one folder per config)
│   ├── sgd_lr0.1_wd1e-4_20ep_mul/   # Best: 87.50%
│   ├── adam_lr0.001_wd1e-4_10ep_cos/
│   ├── sgd_lr0.1_wd5e-4_10ep_mul/
│   ├── sgd_lr0.01_wd5e-4_10ep_mul/
│   └── summary.json
└── data/                      # CIFAR-10 (auto-downloaded)
```

## Experiment Configurations

| Config | Optimizer | LR | Weight Decay | Epochs | Scheduler | Best Acc |
|--------|-----------|-----|--------------|--------|-----------|----------|
| 1 | SGD | 0.1 | 1e-4 | 20 | MultiStep [10,15] | **87.50%** |
| 2 | Adam | 0.001 | 1e-4 | 10 | Cosine | 84.09% |
| 3 | SGD | 0.1 | 5e-4 | 10 | MultiStep [5,8] | 83.72% |
| 4 | SGD | 0.01 | 5e-4 | 10 | MultiStep [5,8] | 82.66% |

## Each Experiment Contains

- `config.json` - Hyperparameters
- `metrics.json` - Training history
- `accuracy.png` - Train/Val accuracy plot
- `loss.png` - Train/Val loss plot
- `learning_rate.png` - LR schedule
- `model_best.pth` - Best checkpoint
- `model_final.pth` - Final checkpoint

## Loading a Trained Model

```python
import torch
from models.resnet32 import build_resnet32_cifar10

checkpoint = torch.load('experiments/sgd_lr0.1_wd1e-4_20ep_mul/model_best.pth')
model = build_resnet32_cifar10()
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Accuracy: {checkpoint['best_acc']:.2f}%")
```

## Requirements

```
torch>=1.9.0
torchvision>=0.10.0
tqdm
matplotlib
```
