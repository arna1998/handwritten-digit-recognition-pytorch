print("PREDICT CNN SCRIPT STARTED ✅")

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# ---------------- Debug info ----------------
print("Current directory:", os.getcwd())
print("Files here:", os.listdir())

# ---------------- CNN Model ----------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------------- Device ----------------
device = torch.device("cpu")

# ---------------- Load Model ----------------
model = CNN().to(device)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
model.eval()

print("✅ CNN model loaded")

# ---------------- Image Transform ----------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ---------------- Load Image ----------------
image_path = "sample.png"
print("Loading image:", image_path)

image = Image.open(image_path)
image = transform(image)
image = image.unsqueeze(0)  # add batch dimension

# ---------------- Predict ----------------
with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

print("🧠 Predicted Digit (CNN):", predicted.item())

input("Press Enter to exit...")
