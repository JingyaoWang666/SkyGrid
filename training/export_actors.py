"""Export the two selected SkyGrid policies as CPU-only inference parameters."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch

from training.ippo.checkpoint import file_hash, read_checkpoint
from training.ippo.model import MASK_SIZE
from training.skygrid_env import FEATURE_COUNT


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "models"
ALGORITHMS = {"ippo": 1, "mappo": 2}
HIDDEN = 128
FORMAT = 1


def export_actor(checkpoint, algorithm):
    """Layout: 48-byte header, then each layer's input-major matrix and bias."""
    state = read_checkpoint(checkpoint)
    contract = state["contract"]
    if contract["algorithm"] != algorithm or state["config"]["hidden_size"] != HIDDEN:
        raise ValueError(f"expected a {HIDDEN}-unit {algorithm} checkpoint")
    tensors = state["model"]
    shapes = [(HIDDEN, FEATURE_COUNT), (HIDDEN, HIDDEN), (MASK_SIZE, HIDDEN)]
    expected = {f"actor.{i}.{what}" for i in (0, 2, 4) for what in ("weight", "bias")}
    if expected != {name for name in tensors if name.startswith("actor.")}:
        raise ValueError("incompatible actor layers")
    body = bytearray()
    for layer, (outputs, inputs) in zip((0, 2, 4), shapes, strict=True):
        weight, bias = (tensors[f"actor.{layer}.{k}"] for k in ("weight", "bias"))
        if weight.shape != (outputs, inputs) or bias.shape != (outputs,):
            raise ValueError(f"invalid shape for actor layer {layer}")
        for tensor in (weight.T, bias):
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError("actor weights must be finite float32")
            body.extend(tensor.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())
    header = struct.pack("<8s10I", b"SGACTOR\0", FORMAT, ALGORITHMS[algorithm],
                         contract["model_version"], contract["policy_version"],
                         contract["environment_version"], contract["encoding_version"],
                         FEATURE_COUNT, HIDDEN, MASK_SIZE, len(body) // 4)
    blob = header + body
    return blob, {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                  "checkpoint_sha256": file_hash(checkpoint), "update": state["progress"]["update"]}


def export_all(results, output, check=False):
    manifest = {"format": FORMAT, "layers": [FEATURE_COUNT, HIDDEN, HIDDEN, MASK_SIZE]}
    assets = {}
    for name in ALGORITHMS:
        folder = results / f"{name}-v1"
        blob, entry = export_actor(folder / f"{name}.pt", name)
        selected = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        if (entry["checkpoint_sha256"] != selected["sha256"]
                or entry["update"] != selected["checkpoint_update"]):
            raise ValueError(f"{name} does not match its selection record")
        assets[f"{name}.sga"] = blob
        manifest[name] = entry
    assets["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
    for name, data in assets.items():
        path = output / name
        if check:
            # Text files may use CRLF on Windows.
            actual = path.read_text(encoding="utf-8").encode() if name.endswith(".json") else path.read_bytes()
            if actual != data:
                raise ValueError(f"stale exported asset: {path}")
        else:
            path.write_bytes(data)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "training" / "results")
    parser.add_argument("--output", type=Path, default=ASSETS)
    parser.add_argument("--check", action="store_true", help="verify existing exports without writing")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(export_all(args.results, args.output, args.check), indent=2))
