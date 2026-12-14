"""Merge expert checkpoints without training: a uniform weight average, TIES-merging of the task vectors expert minus base as in the reference implementation, or TIES applied stage by stage to the previous merge and the next expert."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def load(d):
    out = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def trim_thresholds(base, experts, density):
    """Per expert, the magnitude at or above which a task-vector entry survives: top `density` of the whole flattened task vector (reference topk_values_mask)."""
    out = []
    for e in experts:
        flat = torch.cat([(e[k].float() - base[k].float()).abs().flatten() for k in base])
        d = flat.numel()
        out.append(flat.kthvalue(d - int(d * density)).values.item())
        del flat
    return out


def trimmed(base, experts, thresholds, k):
    tv = torch.stack([e[k].float() - base[k].float() for e in experts])
    keep = tv.abs() >= torch.tensor(thresholds).view(-1, *([1] * (tv.dim() - 1)))
    return tv * keep, keep.float().mean().item()


def ties(base, experts, density, lam, dtype):
    """TIES-merging of the task vectors expert minus base: trim each to its top `density` by magnitude, elect every sign by mass, average the agreeing entries."""
    thresholds = trim_thresholds(base, experts, density)
    sign_sum, kept, merged = 0.0, [], {}
    for k in base:
        tv, _ = trimmed(base, experts, thresholds, k)
        sign_sum += torch.sign(tv.sum(0)).sum().item()
    majority = 1.0 if sign_sum > 0 else -1.0 if sign_sum < 0 else 0.0
    for k in base:
        tv, frac = trimmed(base, experts, thresholds, k)
        kept.append((frac, base[k].numel()))
        sign = torch.sign(tv.sum(0))
        sign[sign == 0] = majority
        agree = torch.where(sign.unsqueeze(0) > 0, tv > 0, tv < 0)
        sel = tv * agree
        mean = sel.sum(0) / (sel != 0).sum(0).float().clamp(min=1)
        merged[k] = (base[k].float() + lam * mean).to(dtype)
    return merged, {"thresholds": thresholds, "majority_sign": majority, "kept_fraction": sum(f * n for f, n in kept) / sum(n for _, n in kept)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["uniform", "ties", "ties_seq"], required=True)
    ap.add_argument("--base", required=True, help="the model the experts were trained from; its tokenizer, chat template and configs are copied")
    ap.add_argument("--experts", nargs="+", required=True, help="in stage order for ties_seq")
    ap.add_argument("--out", required=True)
    ap.add_argument("--density", type=float, default=0.2, help="TIES: fraction of every task vector kept by magnitude")
    ap.add_argument("--lam", type=float, default=1.0, help="TIES: scale of the merged task vector")
    args = ap.parse_args()
    base = load(args.base)
    experts = [load(d) for d in args.experts]
    for e in experts:
        assert e.keys() == base.keys() and all(e[k].shape == base[k].shape for k in base)
    dtype = next(iter(base.values())).dtype
    merged, manifest = {}, {"mode": args.mode, "base": args.base, "experts": args.experts, "dtype": str(dtype)}
    if args.mode == "uniform":
        for k in base:
            merged[k] = torch.stack([e[k].float() for e in experts]).mean(0).to(dtype)
    elif args.mode == "ties":
        merged, info = ties(base, experts, args.density, args.lam, dtype)
        manifest.update({"density": args.density, "lambda": args.lam, "elect": "mass", "aggregate": "dis-mean", "zero_sign": "majority", **info})
    else:
        merged, steps = experts[0], []
        for e in experts[1:]:
            merged, info = ties(base, [merged, e], args.density, args.lam, dtype)
            steps.append(info)
        manifest.update({"density": args.density, "lambda": args.lam, "elect": "mass", "aggregate": "dis-mean", "zero_sign": "majority", "steps": steps})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in Path(args.base).iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not f.name.startswith("model.safetensors"):
            shutil.copy(f, out / f.name)
    save_file(merged, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "merge_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("experts",)}, indent=1))


if __name__ == "__main__":
    main()
