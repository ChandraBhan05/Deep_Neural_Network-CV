import heapq
import pickle
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.cluster import KMeans

def apply_l1_pruning(model, amount=0.90):
    params = [(m, "weight") for m in model.modules()
              if isinstance(m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
    for module, _ in params:
        prune.remove(module, "weight")
    return model

def calculate_sparsity(model):
    zero_count, total = 0, 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            zero_count += (m.weight.detach() == 0).sum().item()
            total += m.weight.numel()
    return zero_count / max(total, 1)

def huffman_encode(values):
    counts = Counter(int(v) for v in values)
    if not counts:
        return {"payload": b"", "codes": {}, "bit_length": 0, "value_count": 0}
    heap, serial = [], 0
    for sym, count in counts.items():
        heapq.heappush(heap, (count, serial, ("leaf", sym)))
        serial += 1
    if len(heap) == 1:
        codes = {heap[0][2][1]: "0"}
    else:
        while len(heap) > 1:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            heapq.heappush(heap, (a[0]+b[0], serial, ("node", a[2], b[2])))
            serial += 1
        codes = {}
        def visit(node, prefix):
            if node[0] == "leaf":
                codes[node[1]] = prefix or "0"
            else:
                visit(node[1], prefix+"0")
                visit(node[2], prefix+"1")
        visit(heap[0][2], "")
    bits = "".join(codes[int(v)] for v in values)
    bit_length = len(bits)
    bits += "0" * ((8-len(bits)%8)%8)
    payload = bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))
    return {"payload": payload, "codes": codes, "bit_length": bit_length,
            "value_count": len(values)}

def huffman_decode(encoded):
    reverse = {code: sym for sym, code in encoded["codes"].items()}
    bits = "".join(f"{b:08b}" for b in encoded["payload"])[:encoded["bit_length"]]
    out, current = [], ""
    for bit in bits:
        current += bit
        if current in reverse:
            out.append(reverse[current])
            current = ""
    if len(out) != encoded["value_count"]:
        raise ValueError("Huffman decoding failed")
    return np.asarray(out, dtype=np.int32)

def compress_model(model, output_path, clusters=32):
    package = {"format": "alexnet-cifar10-v1", "layers": {}, "other": {}}
    for name, tensor in model.state_dict().items():
        arr = tensor.detach().cpu().numpy()
        if name.endswith(".weight") and arr.ndim in (2, 4):
            mask = (arr != 0).reshape(-1)
            values = arr.reshape(-1)[mask].astype(np.float32)
            packed_mask = np.packbits(mask.astype(np.uint8)).tobytes()
            if len(values):
                k = min(clusters, len(values))
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = km.fit_predict(values.reshape(-1, 1)).astype(np.int32)
                centers = km.cluster_centers_.reshape(-1).astype(np.float32)
            else:
                labels, centers = np.asarray([], dtype=np.int32), np.asarray([0], dtype=np.float32)
            package["layers"][name] = {
                "shape": arr.shape, "mask": packed_mask, "mask_len": mask.size,
                "centers": centers, "codes": huffman_encode(labels)}
        else:
            package["other"][name] = arr
    with open(output_path, "wb") as f:
        pickle.dump(package, f, protocol=pickle.HIGHEST_PROTOCOL)
    return package

def reconstruct_state(package):
    state = {n: torch.tensor(a) for n, a in package["other"].items()}
    for name, info in package["layers"].items():
        mask = np.unpackbits(np.frombuffer(info["mask"], dtype=np.uint8))[:info["mask_len"]].astype(bool)
        ids = huffman_decode(info["codes"])
        flat = np.zeros(info["mask_len"], dtype=np.float32)
        if ids.size:
            flat[mask] = info["centers"][ids]
        state[name] = torch.from_numpy(flat.reshape(info["shape"]))
    return state

def save_reconstructed(package, model, path):
    model.load_state_dict(reconstruct_state(package))
    torch.save({"model_state_dict": model.state_dict()}, path)
    return model
