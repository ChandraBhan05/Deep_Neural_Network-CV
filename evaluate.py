import argparse
import torch
from src.model import AlexNetCIFAR10
from src.data import get_loaders
from src.utils import get_device, evaluate, file_size_mb

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--data-dir", default="./data")
    a = p.parse_args()
    _, test_loader = get_loaders(a.data_dir, a.batch_size)
    device = get_device()
    model = AlexNetCIFAR10().to(device)
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    loss, acc = evaluate(model, test_loader, device)
    print(f"Test loss: {loss:.4f}; test accuracy: {acc:.2f}%")
    print(f"Checkpoint size: {file_size_mb(a.checkpoint):.2f} MB")

if __name__ == "__main__":
    main()
