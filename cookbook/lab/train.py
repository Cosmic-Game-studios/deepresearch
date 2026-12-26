"""Small RL experiment on measured rig outcomes. This policy is five logits, no LLM."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
RIGS = ("center", "fixed_45cm", "frozen", "edge_origin", "parent_pivot")
WIDTHS = (75, 90, 120)
YAW = (0, 37)
ANGLES = (0, 30, 60, 90)


def outcomes(path):
    table = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            rig = r["rig"]
            key = int(r["width_cm"]), int(r["parent_deg"]), int(r["angle_deg"])
            if key in table[rig]:
                raise ValueError(f"duplicate {key}")
            err = float(r["corner_error_mm"])
            if not math.isfinite(err) or int(r["pass"]) != int(err <= 1):
                raise ValueError("Invalid error or result")
            table[rig][key] = int(r["pass"])
    keys = {(w, y, a) for w in WIDTHS for y in YAW for a in ANGLES}
    if set(table) != set(RIGS) or any(set(t) != keys for t in table.values()):
        raise ValueError("Incomplete pose matrix")
    return table


def probabilities(logits):
    vals = [math.exp(z - max(logits)) for z in logits]
    return [v / sum(vals) for v in vals]


def train(reward, seed, steps=64, k=8, lr=0.20):
    # All actions in a batch share the same five logits. Since sum(A_i)=0,
    # the -p term in the softmax score gradient cancels exactly.
    rng = random.Random(seed)
    logits = [0.0] * len(reward)
    for _ in range(steps):
        sample = rng.choices(range(len(reward)), probabilities(logits), k=k)
        total = sum(reward[i] for i in sample)
        for i in sample:
            advantage = reward[i] - (total - reward[i]) / (k - 1)
            logits[i] += lr * advantage / k
    return probabilities(logits)


def run(poses):
    t = outcomes(poses)
    passing = [sum(t[r].values()) for r in RIGS]
    # An illustrative split inside a hand-designed fixture, not a blind benchmark.
    def labels(widths, yaw, angles):
        return [int(all(t[r][w, yaw, a] for w in widths for a in angles)) for r in RIGS]
    test_rigs = labels([120], 37, ANGLES)
    contract = {
        "closed": labels([75, 90], 0, [0]),
        "only_90cm": labels([90], 0, ANGLES),
        "two_widths": labels([75, 90], 0, ANGLES),
    }
    complete = {r: sum(all(t[r][w, y, a] for a in ANGLES)
                       for w in WIDTHS for y in YAW) for r in RIGS}
    reward = {}
    for name, res in contract.items():
        scores = []
        for seed in range(128):
            p = train(res, seed)
            scores.append(sum(pi * correct for pi, correct in zip(p, test_rigs)))
        reward[name] = dict(rewards=res, mean=mean(scores), sd=pstdev(scores))
    return dict(rigs=RIGS, passing_poses=passing, test_rigs=test_rigs, passing_doors=complete,
                seeds=128, steps=64, batch=8, learning_rate=0.2, contract=reward)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("poses", nargs="?", type=Path, default=ROOT / "poses.csv")
    print(json.dumps(run(ap.parse_args().poses), indent=2))
