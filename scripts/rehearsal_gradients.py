"""Gradient norms of rehearsal and replay steps and the rehearsal scales of matched gradient.

For stages 2 to 5 of rehearsal on expert responses (shared budget and b = 7) and of token-level replay (Replay (shared, token) and Replay (b = 7, token)), with rollout seed 0: the median gradient norm before clipping of the replay steps (cross-entropy on stored responses for rehearsal, the token-level loss toward the previous student for replay) and of the new-domain steps of the same stage, and their ratio. The scale of rehearsal with matched gradient in each stage is the median replay-step norm of token-level replay over that of rehearsal in the same stage and budget, stage 2 taken from the shared budget, whose replay file stage 2 of the fixed share uses ("expert"). The scales of self-rehearsal follow the same rule from its unscaled run with b = 7 (cl_lmc_sr-f7_<domain>, "self"), once that run's four stages are logged. --scales writes both sets in the format that run/seq_arm.sh reads for the -gm arms.

Needs files that the repository does not ship: the training metrics logs ($ROOT/logs/latent_mopd/<run>.metrics.log, written by run/train.sh). The gradient-clipping threshold is read from the actor config of the patched LastOPD ($LASTOPD/verl/verl/trainer/config/actor/dp_actor.yaml), which run/train.sh does not override.
"""
import argparse
import json
import os
import re
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ROOT", REPO))
LASTOPD = Path(os.environ.get("LASTOPD", REPO / "LastOPD"))
LOGS = ROOT / "logs" / "latent_mopd"
STAGES = ["math", "code", "safety", "if"]
# configuration: (run name, its own stages); a fixed share trains from stage 3 on, after the stage 2 of the shared budget.
ARMS = {"Rehearsal, shared budget": ("cl_lmc_er", STAGES), "Rehearsal, fixed share": ("cl_lmc_er-f7", STAGES[1:]),
        "Replay (shared, token)": ("cl_lmc_a1", STAGES), "Replay (b = 7, token)": ("cl_lmc_a1-f7", STAGES[1:])}
# Scales: (replay-step norms of token-level replay, of rehearsal) by stage; stage 2 of the fixed share is that of the shared budget.
SCALE_RULE = {"math": ("Replay (shared, token)", "Rehearsal, shared budget")} | {d: ("Replay (b = 7, token)", "Rehearsal, fixed share") for d in STAGES[1:]}
SELF_CALIBRATION = "cl_lmc_sr-f7"
STEP = re.compile(r"\S+ \S+ - Step (\d+): (\{.*)")


def grad_clip():
    """The actor's gradient-clipping threshold of the patched LastOPD."""
    cfg = LASTOPD / "verl/verl/trainer/config/actor/dp_actor.yaml"
    m = re.search(r"^grad_clip:\s*([0-9.e+]+)\s*$", cfg.read_text(), re.M) if cfg.exists() else None
    if not m:
        raise SystemExit(f"no grad_clip in {cfg}: build LastOPD with ./setup.sh or set LASTOPD")
    return float(m.group(1))


def value(text, key):
    m = re.search(re.escape(key) + r"': (?:tensor\()?([-0-9.e+]+)", text)
    return float(m.group(1)) if m else None


def grad_norms(name):
    """Pre-clip gradient norms of the replay steps (teacher index above 0) and of the new-domain steps of one stage's metrics log."""
    replay, new = [], []
    for raw in open(LOGS / f"{name}.metrics.log", errors="replace"):
        m = STEP.match(raw)
        if m:
            g, idx = value(m.group(2), "actor/grad_norm"), value(m.group(2), "latent_mopd/teacher_idx")
            (replay if idx else new).append(g)
    return replay, new


def summary(xs, clip):
    return {"n": len(xs), "median": st.median(xs), "median_clipped": st.median(min(x, clip) for x in xs)} if xs else None


def self_scales(grads):
    """Scales of self-rehearsal from its unscaled run with b = 7, or None and the reason while a stage of that run is not logged in full."""
    out = {"calibration": {}, "token_median": {}, "scale": {}}
    for k, d in enumerate(STAGES, start=2):
        name = f"{SELF_CALIBRATION}_{d}"
        if not (LOGS / f"{name}.metrics.log").exists():
            return None, f"{name} has no metrics log"
        replay, new = grad_norms(name)
        want = (7 * (k - 1), 21)
        if (len(replay), len(new)) != want:
            if len(replay) <= want[0] and len(new) <= want[1]:
                return None, f"{name} has logged {len(replay)} of {want[0]} replay and {len(new)} of {want[1]} new-domain steps"
            raise SystemExit(f"{name}: {len(replay)} replay and {len(new)} new-domain steps logged, expected {want[0]} and {want[1]}")
        out["calibration"][d] = {"replay_median": st.median(replay), "new_median": st.median(new), "replay": replay}
        out["token_median"][d] = grads["Replay (shared, token)" if k == 2 else "Replay (b = 7, token)"][d]["replay"]["median"]
        out["scale"][d] = out["token_median"][d] / out["calibration"][d]["replay_median"]
    return out, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="")
    ap.add_argument("--scales", default="", help="write the rehearsal scales ({'expert': {domain: scale}, 'self': {...}}) to this file")
    args = ap.parse_args()
    missing = [f"{base}_{d}" for base, stages in ARMS.values() for d in stages if not (LOGS / f"{base}_{d}.metrics.log").exists()]
    if len(missing) == sum(len(stages) for _, stages in ARMS.values()):
        raise SystemExit(f"no training metrics logs in {LOGS} (they are not shipped; run/train.sh writes <run>.metrics.log there)")
    clip = grad_clip()
    out = {"grad_norms": {}, "expert_scales": {}, "self_rehearsal_scales": None}
    for label, (base, stages) in ARMS.items():
        rows = {}
        for d in stages:
            name = f"{base}_{d}"
            if not (LOGS / f"{name}.metrics.log").exists():
                continue
            replay, new = grad_norms(name)
            rows[d] = {"grad_clip": clip, "replay": summary(replay, clip), "new": summary(new, clip),
                       "ratio_median": st.median(replay) / st.median(new) if replay and new else None}
        out["grad_norms"][label] = rows
    grads = out["grad_norms"]
    for d, (tok, reh) in SCALE_RULE.items():
        if d in grads[tok] and d in grads[reh] and grads[tok][d]["replay"] and grads[reh][d]["replay"]:
            out["expert_scales"][d] = grads[tok][d]["replay"]["median"] / grads[reh][d]["replay"]["median"]
    out["self_rehearsal_scales"], why = self_scales(grads)
    print(f"gradient clipping at {clip:g}; stages without a metrics log: {', '.join(missing) or 'none'}")
    print("median gradient norm before clipping on replay and new-domain steps, and their ratio")
    for label, rows in grads.items():
        print(f"  {label:26s} " + "; ".join(f"{d} {r['replay']['median'] if r['replay'] else float('nan'):.2f} / {r['new']['median']:.2f} ({r['ratio_median'] or float('nan'):.3f})"
                                            for d, r in rows.items()))
    print("rehearsal scales, matched gradient (expert responses): " + " ".join(f"{d} {s:.2f}" for d, s in out["expert_scales"].items()))
    sr = out["self_rehearsal_scales"]
    print("rehearsal scales, self-rehearsal: " + (" ".join(f"{d}={s:.4f}" for d, s in sr["scale"].items()) if sr else f"not yet, {why}"))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    if args.scales:
        json.dump({"expert": out["expert_scales"]} | ({"self": sr["scale"]} if sr else {}), open(args.scales, "w"), indent=1)


if __name__ == "__main__":
    main()
