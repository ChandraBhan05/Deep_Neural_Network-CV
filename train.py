import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
from src.model import AlexNetCIFAR10
from src.data import get_loaders
from src.utils import get_device, evaluate, ensure_dir

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--output-dir", default="./outputs")
    a = p.parse_args()
    ensure_dir(a.output_dir)
    device = get_device()
    train_loader, test_loader = get_loaders(a.data_dir, a.batch_size)
    model = AlexNetCIFAR10().to(device)
    optimizer, criterion = Adam(model.parameters(), lr=a.lr, weight_decay=5e-4), nn.CrossEntropyLoss()
    best = 0.0
    for epoch in range(a.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{a.epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1}: train_loss={total_loss/max(total,1):.4f}, "
              f"train_acc={100*correct/max(total,1):.2f}%, test_acc={test_acc:.2f}%")
        if test_acc > best:
            best = test_acc
            torch.save({"model_state_dict": model.state_dict(),
                        "epoch": epoch+1, "test_accuracy": test_acc},
                       f"{a.output_dir}/baseline_best.pth")
    print(f"Best test accuracy: {best:.2f}%")

if __name__ == "__main__":
    main()
