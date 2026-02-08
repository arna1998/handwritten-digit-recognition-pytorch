print("PREDICT SCRIPT STARTED ✅")

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

print("Current directory:", os.getcwd())
print("Files here:", os.listdir())

class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

device = torch.device("cpu")

model = NeuralNet().to(device)
model.load_state_dict(torch.load("digit_model.pth", map_location=device))
model.eval()

print("✅ Model loaded")

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

image_path = "sample.png"
print("Loading image:", image_path)

image = Image.open(image_path)
image = transform(image)
image = image.unsqueeze(0)

with torch.no_grad():
    outputs = model(image)
    _, predicted = torch.max(outputs, 1)

print("🧠 Predicted Digit:", predicted.item())

input("Press Enter to exit...")
