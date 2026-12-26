# Open the Door | Lab notebook

This is a finite experiment about rewards. Five hand-written rigs and three decoders are the full candidate sets. No model API, private data, model weights or network connection are required.

## Reproduce the numbers in seconds

From this directory, run the following commands with Python 3.12. The reference run used CPython 3.12.16 on Linux. Only standard-library modules are needed for these three commands.

```sh
python3 train.py
python3 stream.py
python3 verify.py
```

[Measured Blender poses](poses.csv) · [Policy output](policy.json) · [Stream results](stream.json) · [Proposed pilot settings](pilot.json)

**The expected counts are 30/30 doors at rest and 14/30 across all four poses.** The expected probabilities are 40.00%, 59.52% and 85.23%. The verification script checks the measured hinge positions against the chord equation, policy statistics, exhaustive UTF-8 test counts, mixture totals, budget calculations, mixed-group probabilities and study-size example.

## Regenerate the 3D measurements

Use a fresh Blender 4.3.2 background process with its bundled glTF importer and exporter. Do not paste the script into a working scene. It resets the scene between export and reimport. The CSV output path must be new.

```sh
blender -b --factory-startup --python-exit-code 1 --python door.py -- replay.csv --keep
python3 verify.py replay.csv
```

Omit `--keep` to discard temporary exports. With it, inspect the 30 GLBs in the new `replay.assets` directory. The four keyframes index 0°, 30°, 60° and 90°. They sample poses and do not specify a real door's angular velocity.

Each door is a 4 cm thick, 2.1 m high box. Widths are 75, 90 and 120 cm. Parent placement A is the origin. B is shifted by (2.1, −0.8, 0.13) meters and yawed by 37°. Each pose passes if the bidirectional maximum nearest-corner error is at most 1 mm. Hinge midpoint drift is a separate diagnostic for these specific box rigs. This checker is intentionally specific to boxes. It does not evaluate arbitrary meshes, collisions, animation interpolation or game networking.

## What the learner actually does

Each policy is a categorical distribution over the five rigs, initialized with zero logits. Each step samples eight actions with replacement and applies one on-policy REINFORCE leave-one-out update, with learning rate 0.20. No KL penalty, model training service or critic is used. Sampled actions are scored from the CSV. All arms get the same number of policy updates and samples. Their verifier work differs.

| Reward arm | Training poses, unrotated parent | Which rigs get a 1 |
| --- | --- | --- |
| Closed | 75 and 90 cm at 0° | All five |
| One width | 90 cm at all four angles | Fixed offset, edge origin, parent pivot |
| Two widths | 75 and 90 cm at all four angles | Edge origin, parent pivot |

Read out the final probability mass on rigs that pass every pose at 120 cm in placement B. Report the mean and population standard deviation over seeds 0 through 127. The split was designed to illustrate the ambiguity of an underspecified reward. We know the five candidates and their expected properties. This is a demonstration of incentives, with no estimate of effects on frontier models or on a random population of 3D assets.

## What the decoder test checks

`stream.py` enumerates all 512 partitions of a fixed valid ten-byte UTF-8 string into consecutive nonempty chunks. It independently computes the full characters available after each prefix. The script tests final correctness and immediate delivery separately. Malformed input and transport behavior are outside this fixture.

## Which numbers are proposals

`pilot.json` contains cookbook starting values, hypothetical internal costs and the dated [standard-context Grok 4.7 API rates](https://docs.grok.com/developers/models/grok-4.7). The file is a configuration record for planning. It contains no xAI training parameters. Do not use any of the published fixtures as secret release tests.

[Return to the cookbook](../README.md)
