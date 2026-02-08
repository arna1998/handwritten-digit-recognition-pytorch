import torch

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def accuracy(preds, labels):
    _, predictions = torch.max(preds, 1)
    return (predictions == labels).sum().item() / len(labels)
