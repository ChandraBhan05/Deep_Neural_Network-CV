import os
import torch
import torch.nn as nn

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion, loss_sum, correct, total = nn.CrossEntropyLoss(), 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)
