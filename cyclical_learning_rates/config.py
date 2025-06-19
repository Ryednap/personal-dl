# base learning rate for all experiments and all types of schedulers
import torch
from dataclasses import dataclass

seed = 56

base_lr = 0.001

# Learnign rate confif for cyclical learning rates
max_lr = 0.006
step_size = 2000

# Nesterov optimizer parameters
momentum = 0.9

# L2 Weight Decay for all experiments
weight_decay = 0.004

# Maximum number of iterations for training
# As per paper for fixed learning rate should be 70,000 iterations
# for cyclical learning rate it shoudl be 25,000 iterations
max_iter = 70000

# Batch size for training
batch_size = 100

device = "cuda" if torch.cuda.is_available() else "cpu"
