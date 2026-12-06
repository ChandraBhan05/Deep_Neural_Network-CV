import torch
import torch.nn as nn
import numpy as np
import heapq
import json
import os

from torchvision import models
from sklearn.cluster import KMeans
from collections import Counter

# Configuration

PRUNING_RATIO = 0.90
N_CLUSTERS = 32

torch.manual_seed(42)

# ==========================================
# 1. LOAD PRETRAINED ALEXNET
# ==========================================

print("Loading pretrained AlexNet...")

model = models.alexnet(
    weights=models.AlexNet_Weights.DEFAULT
)

# Modify output layer for CIFAR-10
model.classifier[6] = nn.Linear(4096, 10)

model.eval()

total_params = sum(
    p.numel() for p in model.parameters()
)

original_size = total_params * 32

print("\n--- ORIGINAL MODEL ---")
print("Total parameters:", total_params)
print("Original size:", original_size / 8e6, "MB")

# Collect weight tensors separately from biases

weights = []
biases = {}
metadata = []

for name, param in model.named_parameters():

    values = param.detach().cpu().numpy()

    if param.ndim > 1:

        weights.append(values.flatten())

        metadata.append({
            "name": name,
            "shape": list(values.shape),
            "size": values.size
        })

    else:

        biases[name] = values.copy()

all_weights = np.concatenate(weights)

bias_bits = sum(
    b.size * 32 for b in biases.values()
)

# ==========================================
# 2. STAGE 1: L1 MAGNITUDE PRUNING
# ==========================================

print("\n--- STAGE 1: PRUNING ---")

threshold = np.percentile(
    np.abs(all_weights),
    PRUNING_RATIO * 100
)

pruned_weights = all_weights.copy()

pruned_weights[
    np.abs(pruned_weights) < threshold
] = 0

# Store positions of non-zero weights

positions = np.flatnonzero(
    pruned_weights
).astype(np.uint32)

non_zero_weights = pruned_weights[positions]

total_weights = len(all_weights)

non_zero_count = len(non_zero_weights)

sparsity = (
    1 - non_zero_count / total_weights
) * 100

print("Pruning threshold:", threshold)

print("Total weights:", total_weights)

print("Non-zero weights:", non_zero_count)

print("Sparsity:", round(sparsity, 2), "%")

# Calculate sparse storage size
# 32 bits per weight and 32 bits per position

metadata_bits = positions.nbytes * 8

pruned_size = (
    non_zero_count * 32
    + metadata_bits
    + bias_bits
)

print("Pruned size:", pruned_size / 8e6, "MB")

# ==========================================
# 3. STAGE 2: K-MEANS QUANTIZATION
# ==========================================

print("\n--- STAGE 2: QUANTIZATION ---")

print("Running KMeans on", non_zero_count, "weights")

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=1
)

kmeans.fit(
    non_zero_weights.reshape(-1, 1)
)

# Cluster centroids

codebook = kmeans.cluster_centers_.flatten()

codebook = codebook.astype(np.float32)

# Cluster index of each weight

labels = kmeans.labels_.astype(np.uint8)

print("Codebook shape:", codebook.shape)

print("Labels shape:", labels.shape)

# Number of bits required for each index

bits_per_index = int(
    np.ceil(np.log2(N_CLUSTERS))
)

codebook_bits = codebook.nbytes * 8

quantized_size = (
    len(labels) * bits_per_index
    + codebook_bits
    + metadata_bits
    + bias_bits
)

print("Bits per index:", bits_per_index)

print("Quantized size:", quantized_size / 8e6, "MB")

# ==========================================
# 4. STAGE 3: HUFFMAN CODING
# ==========================================

print("\n--- STAGE 3: HUFFMAN CODING ---")

# Calculate frequency of cluster indices

frequency = Counter(labels.tolist())

print("Top 5 frequent indices:")

print(frequency.most_common(5))

# Huffman Coding function

def huffman_encoding(frequency):

    heap = [
        [freq, [symbol, ""]]
        for symbol, freq in frequency.items()
    ]

    heapq.heapify(heap)

    while len(heap) > 1:

        left = heapq.heappop(heap)

        right = heapq.heappop(heap)

        for pair in left[1:]:
            pair[1] = "0" + pair[1]

        for pair in right[1:]:
            pair[1] = "1" + pair[1]

        merged = [
            left[0] + right[0]
        ] + left[1:] + right[1:]

        heapq.heappush(heap, merged)

    codes = dict(heap[0][1:])

    return {
        symbol: code or "0"
        for symbol, code in codes.items()
    }

# Generate Huffman codes

huffman_codes = huffman_encoding(frequency)

print("\nSample Huffman codes:")

for symbol, freq in frequency.most_common(5):

    print(
        "Index:", symbol,
        "Code:", huffman_codes[symbol],
        "Frequency:", freq
    )

# Calculate compressed number of bits

compressed_bits = sum(
    frequency[symbol] * len(huffman_codes[symbol])
    for symbol in frequency
)

average_bits = compressed_bits / len(labels)

print("\nCompressed index bits:", compressed_bits)

print("Average bits per index:", round(average_bits, 2))

# Final compressed size

final_size = (
    compressed_bits
    + codebook_bits
    + metadata_bits
    + bias_bits
)

# ==========================================
# 5. SAVE COMPRESSED MODEL DATA
# ==========================================

# Convert Huffman codes into a packed binary stream

bit_string = "".join(
    huffman_codes[int(label)]
    for label in labels
)

bit_array = np.frombuffer(
    bit_string.encode("ascii"),
    dtype=np.uint8
) - 48

packed_data = np.packbits(bit_array)

np.savez(
    "compressed_alexnet.npz",

    positions=positions,

    codebook=codebook,

    encoded_weights=packed_data,

    valid_bits=compressed_bits,

    huffman_codes=json.dumps(huffman_codes),

    metadata=json.dumps(metadata),

    **biases
)

# ==========================================
# 6. FINAL COMPRESSION RESULTS
# ==========================================

print("\n--- FINAL COMPRESSION SUMMARY ---")

print(
    "Original Model:",
    round(original_size / 8e6, 4), "MB"
)

print(
    "After Pruning:",
    round(pruned_size / 8e6, 4), "MB"
)

print(
    "After Quantization:",
    round(quantized_size / 8e6, 4), "MB"
)

print(
    "After Huffman Coding:",
    round(final_size / 8e6, 4), "MB"
)

print("\n--- COMPRESSION RATIOS ---")

print(
    "Pruning:",
    round(original_size / pruned_size, 2), "x"
)

print(
    "Pruning + Quantization:",
    round(original_size / quantized_size, 2), "x"
)

print(
    "Full Pipeline:",
    round(original_size / final_size, 2), "x"
)

actual_size = os.path.getsize(
    "compressed_alexnet.npz"
) / 1e6

print("\nActual saved file size:", actual_size, "MB")

print("Compressed model data saved successfully!")