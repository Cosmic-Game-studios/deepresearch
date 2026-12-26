"""Verify the bundled measurements, examples and budget arithmetic."""
import csv
import json
from math import ceil, comb, isclose, radians, sin
from pathlib import Path
import sys
import stream
import train

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def check(value, msg):
    if not value:
        raise ValueError(msg)


def verify(path):
    actual = train.run(path)
    saved = read("policy.json")
    for field in ("rigs", "test_rigs", "passing_poses", "passing_doors", "seeds",
                  "steps", "batch", "learning_rate"):
        check(json.loads(json.dumps(actual[field])) == saved[field], field)
    check(actual["passing_poses"] == [6, 12, 6, 24, 24], "pose counts")
    check(list(actual["passing_doors"].values()) == [0, 2, 0, 6, 6], "case counts")
    for arm, scores in actual["contract"].items():
        target = saved["contract"][arm]
        check(scores["rewards"] == target["rewards"], arm)
        for key in ("mean", "sd"):
            check(isclose(scores[key], target[key], abs_tol=1e-10), arm + " " + key)
        print(f'{arm:12s}  {scores["mean"]:.4%}  seed SD {scores["sd"]:.4%}')
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    check(sum(int(r["pass"]) for r in rows if int(r["angle_deg"]) == 0) == 30, "closed")
    for r in rows:
        w = int(r["width_cm"]) * 10
        radius = {"center": w / 2, "fixed_45cm": abs(w / 2 - 450)}.get(r["rig"], 0)
        expected = 2 * radius * sin(radians(int(r["angle_deg"])) / 2)
        check(abs(float(r["hinge_drift_mm"]) - expected) < .01, str(r))
    tests = stream.run()
    check(tests == read("stream.json"), "stream output")
    check([list(v.values()) for v in tests["passes"].values()] ==
          [[16, 16], [512, 1], [512, 512]], "prefix counts")
    cfg = read("pilot.json")
    check(list(map(sum, zip(*cfg["mix"].values()))) == [100, 100], "data shares")
    share, starts = map(sum, zip(*cfg["jobs"].values()))
    check(share == 100 and starts == 10000 and sum(cfg["pilot_spend_pct"].values()) == 100,
          "training shares")
    check(starts / cfg["starts_per_update"] == 250, "optimizer updates")
    check(starts * cfg["samples"] * cfg["generated_tokens_max"] == 1280000000, "tokens")
    rates = cfg["prices"]
    bills = [(rates["fresh"] * (100000 - hits) + rates["cached"] * hits
              + rates["output"] * 10000) / 1e6 for hits in (0, 80000)]
    check(bills == [0.26, 0.14] and round(100*(1-bills[1]/bills[0]), 2) == 46.15, "API")
    plan = cfg["plan_scenarios"]
    costs = [round(52/12*n*c, 2) for n in plan["jobs_per_week"]
             for c in plan["cost_per_completion_usd"]]
    check(costs == [3.47, 6.93, 13.87, 27.73], "monthly costs")
    q = cfg["power"]
    n = 2.8**2 * q["discordance"] / q["effect"]**2
    m = q["cluster_size"]
    clusters = ceil(n * (1+(m-1)*q["icc"]) / m)
    check(round(n) == 980 and clusters == 319 and clusters*m == 1276, "sample plan")
    check(round(100*(1-comb(6,4)/comb(8,4)), 2) == 78.57, "pass@4")
    spread = [[round(100*(1-p**k-(1-p)**k), 2) for k in (4,8,16)] for p in (.01,.1,.5)]
    check(spread == [[3.94,7.73,14.85],[34.38,56.95,81.47],[87.5,99.22,100.0]], "spread")
    print("OK: 120 Blender poses, 3 reward arms, 512 stream splits, pilot and price examples.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else BASE / "poses.csv")
