import argparse
import torch
from src.model import AlexNetCIFAR10
from src.compression import apply_l1_pruning, calculate_sparsity, compress_model, save_reconstructed
from src.utils import ensure_dir, file_size_mb

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="outputs/baseline_best.pth")
    p.add_argument("--sparsity", type=float, default=0.90)
    p.add_argument("--clusters", type=int, default=32)
    p.add_argument("--output-dir", default="outputs")
    a = p.parse_args()
    ensure_dir(a.output_dir)
    model = AlexNetCIFAR10()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    apply_l1_pruning(model, a.sparsity)
    print(f"Actual sparsity: {calculate_sparsity(model)*100:.2f}%")
    binary = f"{a.output_dir}/compressed_model.bin"
    package = compress_model(model, binary, a.clusters)
    save_reconstructed(package, model, f"{a.output_dir}/compressed_model.pth")
    print(f"Compressed binary: {binary} ({file_size_mb(binary):.2f} MB)")
    print(f"Reconstructed checkpoint: {a.output_dir}/compressed_model.pth")

if __name__ == "__main__":
    main()
