import tkinter as tk
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torchvision import transforms

# ----- Model -----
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

# ----- Tkinter -----
WIDTH, HEIGHT = 280, 280
root = tk.Tk()
root.title("Handwritten Digit Recognition")

canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="white")
canvas.pack()

image = Image.new("L", (WIDTH, HEIGHT), "white")
draw = ImageDraw.Draw(image)

def draw_lines(event):
    x, y = event.x, event.y
    r = 8
    canvas.create_oval(x-r, y-r, x+r, y+r, fill="black")
    draw.ellipse([x-r, y-r, x+r, y+r], fill="black")

canvas.bind("<B1-Motion>", draw_lines)

# ----- Predict -----
def predict_digit():
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img = image.copy()
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        _, pred = torch.max(output, 1)

    result_label.config(text=f"Predicted Digit: {pred.item()}")

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, WIDTH, HEIGHT], fill="white")
    result_label.config(text="Draw a digit")

# ----- Buttons -----
btn_frame = tk.Frame(root)
btn_frame.pack()

predict_btn = tk.Button(btn_frame, text="Predict", command=predict_digit)
predict_btn.pack(side=tk.LEFT, padx=10)

clear_btn = tk.Button(btn_frame, text="Clear", command=clear_canvas)
clear_btn.pack(side=tk.LEFT, padx=10)

result_label = tk.Label(root, text="Draw a digit", font=("Arial", 16))
result_label.pack(pady=10)

root.mainloop()
