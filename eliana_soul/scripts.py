import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# ---------------------------
# 1. LOAD & PREPROCESS IMAGE
# ---------------------------

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

img = Image.open("dog.jpg")
x = transform(img).unsqueeze(0)  # shape: (1, 3, 32, 32)

print("\n=== INPUT TENSOR (x) ===")
print(x)
print("shape:", x.shape)

# ---------------------------
# 2. DEFINE TINY CNN
# ---------------------------

conv = nn.Conv2d(
    in_channels=3,
    out_channels=1,    # just 1 filter
    kernel_size=3,
    padding=1,
    bias=True
)

# initialize weights for reproducibility
torch.manual_seed(0)

# ---------------------------
# 3. FORWARD PASS STEP BY STEP
# ---------------------------

# ---- CONV ----
conv_out = conv(x)

print("\n=== CONV OUTPUT ===")
print(conv_out)
print("shape:", conv_out.shape)

# ---- RELU ----
relu_out = F.relu(conv_out)

print("\n=== RELU OUTPUT ===")
print(relu_out)
print("shape:", relu_out.shape)

# ---- MAXPOOL 2×2 ----
pool = nn.MaxPool2d(2)
pool_out = pool(relu_out)

print("\n=== MAXPOOL OUTPUT ===")
print(pool_out)
print("shape:", pool_out.shape)

# ---- FLATTEN ----
flat = pool_out.view(1, -1)

print("\n=== FLATTEN OUTPUT ===")
print(flat)
print("shape:", flat.shape)

# ---- LINEAR LAYER → LOGITS ----
linear = nn.Linear(flat.shape[1], 3)  # 3 classes
logits = linear(flat)

print("\n=== LOGITS ===")
print(logits)
print("shape:", logits.shape)

# ---- SOFTMAX ----
probs = F.softmax(logits, dim=1)

print("\n=== SOFTMAX PROBABILITIES ===")
print(probs)

# ---- CROSS ENTROPY LOSS ----
y_true = torch.tensor([1])  # pretend true class is 1 (dog)

loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, y_true)

print("\n=== LOSS ===")
print(loss.item())
