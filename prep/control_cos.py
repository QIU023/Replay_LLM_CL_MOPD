"""Per-stage schedules of the control arm: the cosine between the balanced alignment gradient and the token gradient that Replay (shared, + all three) logged on each replay step."""
import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))


def stage_cosines(log: Path) -> dict[int, float]:
    """Last logged ``actor/aux_grad_cos`` of every step of one stage that has one."""
    out = {}
    for raw in open(log, errors="replace"):
        m = re.match(r"\S+ \S+ - Step (\d+): (\{.*)", raw)
        if not m:
            continue
        c = re.search(r"'actor/aux_grad_cos': (?:tensor\()?([-0-9.e+]+)", m.group(2))
        if c:
            out[int(m.group(1))] = float(c.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(ROOT / "logs/latent_mopd"))
    ap.add_argument("--arm", default="a11r1-l28")
    ap.add_argument("--out", default=str(ROOT / "data/latent_mopd/control"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for domain in ("math", "code", "safety", "if"):
        cos = stage_cosines(Path(args.logs) / f"cl_lmc_{args.arm}_{domain}.metrics.log")
        if not cos:
            raise SystemExit(f"no aux_grad_cos in the {domain} stage of {args.arm}")
        (out / f"{args.arm}_cos_{domain}.json").write_text(json.dumps({str(k): v for k, v in sorted(cos.items())}, indent=1))
        print(domain, len(cos), "steps", sorted(cos), f"{min(cos.values()):.3f} to {max(cos.values()):.3f}")


if __name__ == "__main__":
    main()
