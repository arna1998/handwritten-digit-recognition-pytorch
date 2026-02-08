import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import DigitClassifier
from utils import get_device, accuracy
import sys

print("Python executable:", sys.executable)


print("TRAIN.PY STARTED ✅")
# -----------------------------
# تنظیمات
# -----------------------------
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001

device = get_device()
print("Using device:", device)

# -----------------------------
# آماده‌سازی داده
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# -----------------------------
# مدل، Loss، Optimizer
# -----------------------------
model = DigitClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.eval()
    total_acc = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_acc += accuracy(outputs, labels)

    avg_acc = total_acc / len(test_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Accuracy: {avg_acc:.4f}")

# -----------------------------
# ذخیره مدل
# -----------------------------
torch.save(model.state_dict(), "digit_model.pth")
print("✅ Model saved as digit_model.pth")
