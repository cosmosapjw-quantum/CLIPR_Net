"""Single-run demonstration. Use the research scripts for repeated time comparisons."""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description="Discover, confirm and apply a signed pair")
    p.add_argument("--seed", type=int, default=2812)
    p.add_argument("--method", choices=("bands", "dense", "tiled"), default="bands")
    p.add_argument("--condition", choices=("stable", "absent", "reverse"), default="stable")
    args = p.parse_args()
    import torch
    from .trial import run
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(args)), allow_nan=False, indent=2))
