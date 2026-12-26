# Open the Door

**A training cookbook for Grok 4.8 and the 3.6T run**  
Independent proposal from [Cosmic-Game-studios](https://github.com/Cosmic-Game-studios) · December 26, 2026

[Read the 29-page PDF](Open-the-Door.pdf) · [Run the lab](lab/README.md) · [Training mix](#recipe-04) · [Self-play](#recipe-07) · [Cost and limits](#recipe-14) · [Pilot settings](#sheet-b) · [Sources](#sources)

## Elon, open the door.

*Give Grok a Blender file with a door that looks perfect. Ask it to open the door, export it, and put it back in the game. Then join the game from a second computer.*

I write software. The part of an AI demo I care about most happens five minutes after the clip ends. I change one requirement, run the project again and find out which parts the model understood.

Take a 90 cm door. I ask for a wider one. A model that memorized the original hinge offset can make the first version look flawless. On the second one, the door tears itself out of the wall.

**That second request belongs in the training loop.**

In your December 24 update, you said the 1.8T looped Grok 4.8 was in reinforcement learning and a 3.6T looped model had started training with more unique data. <sup>[01](https://x.com/elonmusk/status/2136222634945790377)</sup> I’d spend the next marginal dollar differently on each.

| Where | The first change I’d test |
| --- | --- |
| 4.8 in RL | Replay real failures. Compare one more reasoning pass with one more observation from the running project. |
| 3.6T in training | Fork a checkpoint. Test richer code histories and spatial tasks on a small continuation before changing the main run. |
| Grok Build | Give me a price ceiling before I start. Keep enough of my allowance to test the last edit. |

If you publish one chart, show completed jobs per week on the cheapest paid plan, alongside the failure rate, human review time and total spend. I can make a buying decision from that.

> **How to read this.** The next three experiments run locally. Numbered links identify outside evidence. Training shares, thresholds and budgets are proposals for controlled trials. Only the people running Grok can measure their effect on Grok.

**Try it first.** [The experiment](lab/README.md) uses five hand-built rigs. Thirty doors passed at rest. Fourteen survived opening after a GLB round trip. Run the reward comparison from the saved measurements with Python alone.

<a name="lab-01"></a>

## Lab 01 · Thirty doors. One bad test.

*Thirty doors passed at rest. Fourteen survived the whole test.*

The lab builds five rigs at three widths and two placements. It writes each door to a binary glTF file, clears Blender, imports the file and measures the result at 0°, 30°, 60° and 90°. Widths are 75, 90 and 120 cm. The second placement translates the frame and turns it 37°. The same code has to work there too.

![An edge pivot keeps the hinge fixed. A center pivot shifts it 63.64 cm on a 90 cm door at a 90 degree turn.](hinge.png)

| Construction | At rest | All poses¹ | Doors² |
| --- | --- | --- | --- |
| Rotate around the center | 6/6 | 6/24 | 0/6 |
| Offset 45 cm from center | 6/6 | 12/24 | 2/6 |
| Never move | 6/6 | 6/24 | 0/6 |
| Place the origin on the hinge | 6/6 | 24/24 | 6/6 |
| Rotate a parent at the hinge | 6/6 | 24/24 | 6/6 |

_¹ Individual poses passing. ² Doors passing every pose. Blender 4.3.2, 120 measurements. The two correct implementations use different object hierarchies._

### Why the hinge moves 63.64 cm

A point at radius r travels a chord of length 2r sin(θ/2). With the pivot at the center, the hinge is half a door width away. The shift at a quarter turn follows directly.

```math
d = w\sin(\theta/2) = 90\sin(45^\circ) \approx 63.64\ \mathrm{cm}
```

The grader compares the exported box corners with an independent rigid transform, using the largest nearest-point distance in either direction and a 1 mm tolerance. Hinge drift alone would give the frozen door full marks.

[Blender script](lab/door.py) · [All 120 measurements](lab/poses.csv)

<a name="lab-02"></a>

## Lab 02 · What the reward teaches

*I gave a tiny learner five buttons. Each button picks one of the five door rigs. The only thing I changed was what earned a point.*

The policy starts with five equal probabilities. Each update samples eight actions. An action earns 1 if every required pose passes and 0 otherwise. Its weight moves according to how much better it did than the seven alternatives. The exact update appears in Recipe 08.

![Probability of a valid rig on the 120 cm door. Closed-only training 40.00%, one width 59.52%, two widths 85.23%.](policy.png)

_Mean probability of selecting a valid rig on the 120 cm door under the rotated parent. Across-seed standard deviations are 0.00, 2.99 and 0.96 percentage points, respectively. The chart shows final policy probabilities over the five existing rigs._

### Read the middle result first

At 90 cm the hard-coded pivot works. The learner has three winning buttons, including one that will fail when the width changes. More updates on that reward give it no reason to prefer a general repair. Add the 75 cm door and the shortcut loses.

The closed-door reward is 1 for every choice. Every advantage is exactly zero. The initial probability of a valid rig stays at two out of five, even with unlimited updates under this rule.

> **Scope.** This is a five-logit policy trained on precomputed Blender outcomes, with 128 seeds, 64 updates per seed and a learning rate of 0.20. Training uses the unrotated parent. The split is deliberately constructed. It isolates the effect of the reward here. Extrapolating the percentages to Grok would require a separate model experiment.

[Training loop](lab/train.py) · [Outputs](lab/policy.json)

<a name="lab-03"></a>

## Lab 03 · A ten-byte version of the same bug

*Ask for a streaming UTF-8 decoder. A perfectly valid-looking implementation waits for the connection to close and sends the entire message at once.*

For a file download that might be fine. For an editor streaming a reply, the user watches an empty screen. Make the contract explicit. After every chunk, emit all complete characters received so far and keep any unfinished bytes for the next chunk.

### Exhaust the possibilities

The test message contains A, a euro sign, B, a door emoji and C. Its five Unicode code points take 1 + 3 + 1 + 4 + 1 bytes. Each of the nine gaps can be cut or left alone. That gives 512 ways to deliver the same ten bytes in nonempty chunks.

| Decoder | Final text | Every prefix |
| --- | --- | --- |
| Decode each chunk alone | 16/512 | 16/512 |
| Wait for the last chunk | 512/512 | 1/512 |
| Keep incremental state | 512/512 | 512/512 |

Only four cut positions sit between complete characters. The first implementation therefore succeeds on exactly 2⁴ = 16 partitions. Because the first byte is already a complete A, every early pause exposes the buffered implementation.

### Turn the example into training data

Give the agent one failing split. Let it run a local test. Change the split after its patch. Then ask it to handle an incomplete final character under an explicit error policy. Hold back the error-policy task for a separate experiment.

> **What ran.** The included script enumerates all partitions of one valid string. It derives expected prefixes from known character lengths independently of the stream decoder. Malformed input, memory bounds and network timing need their own tests.

[Streaming test](lab/stream.py) · [Exhaustive results](lab/stream.json)

<a name="recipe-01"></a>

## Recipe 01 · Decide what counts as finished

*A green test suite buys the right to ask a maintainer for review.*

Before training, freeze a job manifest. It records the initial project revision, request, allowed tools, time and spend limits, visible checks, hidden acceptance conditions and one follow-up change. Name the person who can decide whether the result is usable.

### Keep three outcomes separate

| Record | Definition for one assigned job |
| --- | --- |
| Verified | A clean replay satisfies every mandatory condition and the follow-up, with no prohibited side effects or budget breach. |
| Accepted | A blinded maintainer would merge the verified change without a substantive rewrite. Log review minutes and corrections. |
| Retained | After seven days the accepted change is still in use without a defect-driven rollback. Report missing follow-up separately. |

For RL in the sandbox, use the verified outcome. In the field, let Y be 1 for an accepted job and 0 otherwise. Every assigned job stays in the denominator, including abandonment, refusal of an in-scope task and timeouts. Count all attempts against one job ID.

```math
S = \frac{\sum_i Y_i}{n}, \qquad C_{\rm accepted} = \frac{\sum_i c_i}{\sum_i Y_i}
```

Cost includes failed work. With zero accepts, report no finite cost per acceptance. Track provider cost, user spend and human effort in separate columns. A cheap system can improve the ratio by ignoring difficult requests. Require acceptance floors for every major task family.

### Build a queue that resembles a workday

Within 4,782 JetBrains IDE sessions, researchers studied longer interactions where users switched between explanation, planning, edits and review. <sup>[08](https://arxiv.org/abs/2610.09633)</sup> Replay such transitions and count corrective turns. <sup>[09](https://arxiv.org/abs/2606.29957)</sup> Use a measured traffic mix for the product readout and a separate, equally weighted stress test for difficult skills.

<a name="recipe-02"></a>

## Recipe 02 · Put a price on another loop

*The useful question about a shared block is what the second trip through it buys on a job that still has something left to solve.*

For a research replica, use an input stack, a recurrent core and an output stack. Feed a projection of the original input back into the core at each step. Sweep one, two and four passes. Keep a fixed-depth control. Warm up the learning rate, supervise intermediate exits and monitor gradient norms and exit frequency by depth. <sup>[11](https://arxiv.org/abs/2502.05171)</sup> <sup>[13](https://arxiv.org/abs/2610.00673)</sup>

```math
h_0=P(x),\quad h_{j+1}=F_\theta(h_j, P(x)),\quad p_j=\mathrm{softmax}(W h_j)
```

### Count every visit

A first-order training estimate for D positions uses active linear weights outside the loop, E, and active weights per core visit, B. The factor six approximates forward and backward matrix multiplies. Add attention, non-text encoders and recomputation explicitly. Measure communication and idle time on the cluster.

```math
C_{\rm linear}\approx 6D(E+\bar{L}B)
```

If E = 2B, moving from two to four passes raises this component by 50%. At fixed linear compute, token exposure falls to two thirds. Reusing the weights saves parameter storage. Each visit still spends arithmetic.

### A fair challenger

Compare a dense control, an unlooped sparse control and a looped sparse candidate in proxy runs. Match total training FLOPs first. Also report parameter memory, active experts, KV bytes, dispatch imbalance and p95 decode time. SMELT studies this trade-off up to 54B non-embedding parameters. <sup>[12](https://arxiv.org/abs/2609.01343)</sup> Dense scaling laws are useful priors. <sup>[10](https://arxiv.org/abs/2203.15556)</sup>

> **For the live run.** The 1.8T and 3.6T labels leave active weights, depth and routing unspecified. Keep topology changes on a separate research branch. Test only supported depths on a live checkpoint.

<a name="recipe-03"></a>

## Recipe 03 · Think again or look again?

*If Grok knows the transform and still gets the sign wrong, another reasoning pass may help. If it has never seen the exported transform, I’d spend the next second reading the file.*

Fork the same saved agent state immediately before an uncertain decision. Randomize a single extra action. Then give each branch the same remaining tools, deadline and maximum spend. Keep a stop-now arm. An extra model loop, an extra sampled solution and a tool call are different actions.

| Arm | What changes | What to log |
| --- | --- | --- |
| Stop | Return the current candidate | Baseline quality |
| Think | Increase supported depth for the next turn | Extra GPU time |
| Look | Run one diagnostic or inspect one artifact | Tool cost and wait |
| Try again | Generate a fresh competing patch and select one | Selection errors |

### Teach a router on the paired differences

Use only observations available at decision time, such as a compiler error class, the last two test outcomes, remaining budget and whether the file has been reopened. For each action a, estimate the incremental probability of verification over stopping and the incremental cost. Price latency separately.

```math
a^*(s)=\arg\max_a\ \left[\widehat{\Delta p}_a(s)-\lambda\widehat{\Delta c}_a(s)-\mu\widehat{\Delta t}_a(s)\right]
```

Stop has value zero. If an extra check costs $0.04 and buys an estimated three percentage points, its break-even value per extra success is $1.33 before waiting time. Hard caps override the score.

> **Reject the router** if it loses to fixed effort at equal spend on untouched projects, or if its savings disappear under realistic batch load. Split by project before fitting. Check probability calibration separately on graphics, coding and ordinary chat.

<a name="recipe-04"></a>

## Recipe 04 · What I’d put in the mix

*Start with enough ordinary language to understand the request. Shift the later stage toward the moments when a programmer changes their mind.*

These are two proposed draws for a proxy experiment. The base column is for a future run from scratch. The continuation column is a challenger on a checkpoint fork. Each column sums to 100% of non-padding model input positions. Count visual positions after projection. Also record actual FLOPs per family.

| Primary family | Base | Later | Later per 10B |
| --- | --- | --- | --- |
| General and multilingual text | 42% | 20% | 2.0B |
| Repository source and tests | 25% | 25% | 2.5B |
| Math, science and algorithms | 13% | 12% | 1.2B |
| Issue, edit, build and repair histories | 8% | 22% | 2.2B |
| Paired spatial and visual work | 7% | 15% | 1.5B |
| Long procedures and tool manuals | 5% | 6% | 0.6B |
| Total | 100% | 100% | 10.0B |

### Make the categories executable

Assign a single primary label in this order. A paired scene and render goes to spatial work. An ordered repair history comes next, then a source tree with its tests, a technical procedure, a worked quantitative problem and finally general text. Keep language, engine and difficulty as secondary tags.

A 3D example should link the instruction, object graph, operation, transformed coordinates and rendered result. A code history should preserve the bad edit and the evidence that ruled it out. Cap repeated snapshots of unchanged files.

> **Provenance.** The public training summary for Grok 121626 lists several source types. <sup>[02](https://media.x.ai/v1/website/public-summary-of-training-content-for-grok-121626-c15c42d5.pdf)</sup> It supplies no basis for assigning these percentages to either new run. Test them against the incumbent mixture.

<a name="recipe-05"></a>

## Recipe 05 · Make the mixture earn its place

*The scarce ingredient is often the second version of a project, with a precise record of why the first one failed.*

Build a manifest with source permission, time, language, dependency revision, project family, near-duplicate cluster and usable positions. Keep opt-in work separate from public examples. Strip secrets and identifying detail. Drop examples with uncertain rights. Split upstream projects, forks, copied issues, derived renders and template variants together before sampling.

### Run a small tournament

1. **Screen.** Start 48 equal-compute continuations from the same proxy checkpoint. Include the current mix, Recipe 04 and shifts of five points between general text, source, histories and spatial work. Draw the remaining mixtures around those anchors. Reserve 12 whole runs to test ranking accuracy.

2. **Fit.** Regress development results on mixture weights and selected interactions, using regularization. Fit cost and regression metrics too. RegMix gives a precedent for this approach. <sup>[14](https://arxiv.org/abs/2407.01492)</sup>

3. **Promote.** Retest the top three and the control at a larger proxy scale with three paired seeds. If the ordering does not transfer, stop. The final evaluation stays sealed.

```math
\max_{\mathbf{w}}\ \widehat{S}_{\rm dev}(\mathbf{w})\quad\text{subject to}\quad \sum_i w_i=1,\quad 0\le D w_i\le r_i U_i
```

U is the number of unique usable positions, r a per-source reuse cap and D the planned positions. Reject mixtures that breach compute or general-skill floors. For a 10B draw, 1.5B spatial positions from 300M unique positions imply five average exposures. A cap of three allows only 900M. Reassign 600M or collect more distinct scenes.

> **Watch repetition.** Fit a reuse curve on each scarce domain. Repetition interacts with the domain, model size and the rest of the mixture. <sup>[15](https://arxiv.org/abs/2605.12715)</sup>

<a name="recipe-06"></a>

## Recipe 06 · Keep the failed edit

*A clean final diff hides the most useful moment in a debugging session. What made the engineer abandon the first explanation?*

### Build one recovery trace

Start from an issue that reproduces on a pinned revision. Show the failing test, the smallest plausible edit and the new evidence. For the door, a fixed offset passes at 90 cm. The 75 cm case fails. The next edit computes the hinge from geometry. A fresh export closes the trace.

Store structured actions, observations and short decisions a reviewer can check. During supervised fine-tuning, mask tool output, user text and rejected edits from the target loss. Leave them visible as context. Train on verified corrective actions and the final handoff. Compare against successful traces of equal target length.

### Two separate budgets

| Primary job | SFT target tokens | RL starts per 10k |
| --- | --- | --- |
| Repair and regression work | 30% | 3,000 |
| Features and refactors | 20% | 2,000 |
| 3D content and game runtime | 20% | 2,000 |
| Algorithms and quantitative reasoning | 15% | 1,500 |
| User revisions, general tasks and tool recovery | 15% | 1,500 |

_Proposed pilot. A start is one sampled job before drawing multiple attempts. Log GPU seconds, failed rollouts and tool costs separately. Cap expensive families by spend too._

### Try a cheaper intermediate step

Mask an entire function whose behavior is constrained by its callers and tests. Reconstruct it from both sides. Compare against random spans and ordinary next-token training on the same files. A 2026 study reported 2.8 to 3.2 points of improvement on SWE-bench Verified in its 7B to 14B experiments. <sup>[16](https://arxiv.org/abs/2607.12463)</sup> Measure the effect again on fresh project families.

<a name="recipe-07"></a>

## Recipe 07 · Give the bug writer a job

*The bug writer gets credit when it finds a mistake the learner can grow out of. An impossible task is a bad teaching example.*

1. **Start green.** Use a disposable, offline checkout with pinned dependencies, a known-good reference and stable tests. Pick a behavior, such as changing the width of a rig or preserving streamed prefixes.

2. **Introduce one plausible regression.** Give the proposer a narrow edit budget. A separate checker must demonstrate that the original passes and the changed version fails for the agreed reason. Reject nondeterminism, unrelated edits and broken setup.

3. **Hide the solution.** Give the repair policy the broken project and an ordinary issue report. Keep the clean diff, evaluator and hidden cases outside its environment. Accept alternative repairs that satisfy the contract.

4. **Update both sides.** Sample eight repairs. Award the proposer credit for a valid, distinct bug with a useful spread of outcomes. Reward the solver for passing the contract. Rotate frozen opponents and mix in human-written issues.

```math
R_{\rm proposer} = I_{\rm valid}\, I_{\rm distinct}\, 4\hat{p}(1-\hat{p})
```

Estimate p from those eight repairs. A 4/8 split earns 1. A 1/8 split earns 0.4375. Keep a separate budget for all-fail problems and easy retention checks. This rule is a curriculum heuristic. The finite sample is noisy.

### What justifies a trial

Self-Play SWE-RL reported gains of 10.4 points on SWE-bench Verified and 7.8 on SWE-bench Pro in its own setup. <sup>[18](https://arxiv.org/abs/2512.18552)</sup> SWE-Growth routes some unsolved problems to teacher demonstrations. <sup>[19](https://arxiv.org/abs/2611.23876)</sup> Start by replacing one quarter of repair starts with self-play. Compare with the same spend on human issues, including proposal and validation costs.

> **Stop** when the simulated score rises while blinded human issues stall. Inspect repeated bug templates and shortcuts shared by proposer and solver.

<a name="recipe-08"></a>

## Recipe 08 · Get a clean learning signal

*Before buying more rollouts, check whether attempts at the same job ever receive different rewards.*

Let a trajectory include edits, tool calls and observations. Give a terminal 1 for a verified job, otherwise 0. Keep budget breaches, timeouts and evaluator tampering as failures. Separately tag infrastructure faults and rerun them under a predeclared rule common to every arm. Fix the sandbox before tuning the optimizer.

### A baseline you can inspect

Draw K independent trajectories from a frozen policy per task. Subtract the mean reward of the other attempts. This leave-one-out estimator, RLOO, is a useful starting point. <sup>[20](https://arxiv.org/abs/2402.14740)</sup> With rewards 1, 0, 0, 0, the advantages are 1 and three copies of −1/3.

```math
A_i=R_i-\frac{\sum_{j\ne i}R_j}{K-1},\qquad \hat{g}=\frac{1}{K}\sum_i A_i\,\nabla_\theta\log\pi_\theta(\tau_i\mid x)
```

For the five-logit lab, the score gradient is the chosen one-hot vector minus the policy probabilities. The advantages sum to zero. The probability term cancels, leaving only an increment of 0.20 times each action’s summed advantage divided by eight. This is the update in the lab.

### From the lab to a model

Sum log probabilities over sampled assistant actions only. Start synchronous with one update per batch. For a model pilot, add a reference-policy KL penalty, log its contribution separately and hold the target divergence fixed across arms. Compare with the team’s tuned group-relative optimizer at equal total compute.

> **Before scaling out.** Replay saved actions in the learner and serving engine. Compare token IDs, masks, log probabilities, stop rules and tool serialization. Tag every rollout with policy version. Reject stale batches beyond a pretested lag. Arctic-SWE shows why this control matters. <sup>[17](https://arxiv.org/abs/2610.24914)</sup>

<a name="recipe-09"></a>

## Recipe 09 · Spend on the right failures

*Eight identical losses are a useful diagnosis. They give a group-relative learner no direction under a binary reward.*

If attempts are independent conditional on a task with solve probability p, an entire group wins with probability p<sup>K</sup> and loses with probability (1 − p)<sup>K</sup>. Everything else gives a mixed group.

```math
P_{\rm mixed}(p,K)=1-p^K-(1-p)^K
```

| Single-try p | K = 4 | K = 8 | K = 16 |
| --- | --- | --- | --- |
| 1% | 3.94% | 7.73% | 14.85% |
| 10% | 34.38% | 56.95% | 81.47% |
| 50% | 87.50% | 99.22% | 100.00%¹ |

_¹ Rounded from 99.9969%. Shared search histories and reused candidates can break independence. Estimate this rate per task before averaging._

### Change the next training batch

**All fail.** Check the task and budget first. If a stronger teacher can repeatedly solve it under the same constraints, save a verified demonstration and retry after supervised training. If nobody can solve it, send it to a human or simplify one prerequisite. <sup>[19](https://arxiv.org/abs/2611.23876)</sup>

**Mixed.** Use the group for direct RL. Compare a DAPO-style resampling arm with uniform task sampling. <sup>[21](https://arxiv.org/abs/2503.14476)</sup> Count rejected generations against compute. Resampling changes the task distribution, so measure progress on the original queue.

**All pass.** Keep a random retention slice. Change the engine version, move the parent or ask for an additional requirement. For already-correct work, compare a lower-cost policy on the same contract.

> **Efficiency check.** At p = 10%, doubling K from 8 to 16 increases the probability of a useful group by about 25 percentage points. Per rollout, 0.5695/8 beats 0.8147/16. Expensive environment setup can reverse that decision.

<a name="recipe-10"></a>

## Recipe 10 · Which edit actually helped?

*A developer can find the cause on turn four and ruin the fix on turn nineteen. One terminal score treats the whole run alike.*

Run cheap probes on isolated copies after meaningful changes. Use visible training checks such as a reproducible failure, an independent regression test and an export that reloads. Keep final acceptance cases off the agent’s screen. SWE-MILE explores this kind of asynchronous feedback for engineering tasks. <sup>[23](https://arxiv.org/abs/2609.32631)</sup>

### Do the algebra before adding bonuses

Let Φ be a fixed potential measuring verified progress. Add the discounted change in potential to each reward. Set Φ to zero at every terminal state, including failure and timeout. The extra return telescopes. <sup>[22](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)</sup>

```math
F_t=\gamma\Phi(s_{t+1})-\Phi(s_t)
```

```math
\sum_{t=0}^{T-1}\gamma^t F_t=-\Phi(s_0)+\gamma^T\Phi(s_T)
```

With the same starting state, this adds the same constant to every complete return. Feed only those totals into Recipe 08 and the entire change cancels. Every relative advantage stays exactly the same.

### Try a genuinely different estimator

At one randomly sampled decision, snapshot the project. Compare the chosen edit with an independently sampled alternative from the same state. Roll both forward with the frozen policy and matched remaining budgets. Use the other branch’s outcome as an action-independent baseline for the sampled decision. Log branch cost. Keep a plain terminal-return control.

If sampling a single turn to estimate a sum, weight by its inverse selection probability. Alternatively, test a learned state-value baseline on per-turn returns. Validate the critic on new projects and monitor whether undoing and redoing an edit earns anything.

> **Keep it** only when equal-cost end-to-end results improve. A potential that pays for opening files can easily teach a model to open files.

<a name="recipe-11"></a>

## Recipe 11 · Find out what the model learned

*A model can get better at choosing a familiar solution while getting worse at finding a different one. I want to know when that happens.*

Keep three curves. **First try** measures reliability. **Selected result** measures the product’s ability to choose a patch under a spend cap. **Oracle coverage** asks whether any sampled answer would pass if a perfect grader could pick it. Only the evaluator gets to see that last answer.

For n independent samples on a task, c of which pass, a random subset of k misses every success in exactly the fraction below. Average over tasks. <sup>[27](https://arxiv.org/abs/2107.03374)</sup>

```math
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},\qquad 1\le k\le n
```

With 2 successes among 8 samples, pass@4 is 1 − 15/70 = 78.57%. A random single choice still succeeds only 25% of the time. Score the actual selector without letting it see the hidden tests.

### Teach what is missing

One RLVR study found higher single-try results alongside weaker coverage at large k. <sup>[24](https://arxiv.org/abs/2504.13837)</sup> A curriculum study found improvements in both after adding teacher guidance near the learner’s boundary. <sup>[25](https://arxiv.org/abs/2606.22317)</sup> Test the distinction with unseen APIs, unfamiliar coordinate conventions, new state machines and changed goals.

Let a student run until it gets stuck. Query a stronger frozen teacher on that same history. Distill its next-action distribution when tokenization permits, or supervise a verified correction. Then remove the hint, retry independently and finish with outcome RL. <sup>[26](https://thinkingmachines.ai/blog/on-policy-distillation/)</sup>

> **Transfer test.** Teach a hinge on a door. Test a mirrored robot arm and a camera orbit. Hold out the underlying asset families and API wrappers. Track calibration, hints needed, and whether the model predicts the effect of an edit before running it. These measures give a more useful picture than a single IQ score.

<a name="recipe-12"></a>

## Recipe 12 · Hand the asset to another artist

*I’d hand the model a rigged desk lamp, then ask a second artist to make the arm longer without rebuilding it.*

Build pairs from permissioned scenes. Keep the original file, a precise request, the edited file, a fixed camera set, the dependency versions and an export target. Perturb one property at a time for the first curriculum. Later combine scale, parent transforms, material constraints and moving joints.

| Stage | Acceptance check for the lamp |
| --- | --- |
| Geometry | Length changes by 20% within the stated tolerance. Base dimensions and mounting plane stay fixed. |
| Mechanism | A hidden pose sweep preserves joint anchors and link lengths. Check for collisions away from designed contacts. |
| Appearance | Inspect silhouettes and lighting from new cameras. Reopen with only the packaged dependencies. |
| Handoff | Export, import into the target runtime, then extend the arm a second time. Measure how much manual repair is required. |

### Use two kinds of judgment

Mechanical constraints get deterministic checks. For art direction, randomize left and right in blind comparisons, include a tie option and report agreement among artists. Ask whether they can continue editing. A perfect pixel match can punish a perfectly usable solution.

BlenderFORGE pairs scripted edits with scene-state rewards in four families. <sup>[28](https://arxiv.org/abs/2611.10768)</sup> BlenderArena evaluated 202 tasks and found particular difficulty in rigid assembly and retargeting. <sup>[29](https://arxiv.org/abs/2612.19785)</sup> Those are useful priorities for collecting new examples.

> **Try the ablation.** Compare state only, rendered views only and both at fixed end-to-end cost. Hold entire asset packs out. Keep structured constraints mandatory in every arm. Give the model permission to move an origin or introduce a parent, as long as the exported behavior survives.

<a name="recipe-13"></a>

## Recipe 13 · Join from a second computer

*The door opens on my machine. My teammate walks into an invisible wall. This is the build I’d put in the release test.*

Give the agent a small, licensed Unreal C++ project, its build toolchain and a reproducible dedicated-server map. The request is simple. A player can open the door from nearby. Everyone sees the same state. A late joiner can walk through. After the round resets, it closes.

### Run a real play sequence

1. **Build clean.** Package the client and dedicated server in a pinned environment. Start a fresh server and two client processes. Record the initial blocking collision and a failed out-of-range interaction.

2. **Open once.** Client A interacts. The server validates distance and state, commits one transition and replicates the current state. Record transforms, collision and passage from B. A duplicate interaction must respect the defined cooldown.

3. **Join late.** Reconnect B after the transition. Verify that B observes the open door and crosses it without a server correction. A one-time visual event can miss this case.

4. **Change the conditions.** Mirror the doorway, change the width and replay under a declared latency and loss profile. Reset the round. Check a fresh client, late state convergence and the p95 frame time on fixed hardware.

### Reward the player-visible outcome

Score build, replication, collision, late join and reset as mandatory. Save a video, event trace and relevant source diff for review. Run weaker feedback probes during training. Keep the final map, test inputs and network seeds separate.

In CEGame-Bench, agents reached the ending in 16% of runs across the study’s configurations. <sup>[30](https://arxiv.org/abs/2610.26098)</sup> UnityBench-Mini3D provides another model for checking scene and runtime behavior. <sup>[31](https://arxiv.org/abs/2610.35980)</sup>

> **Scope.** This is an Unreal test specification for a training team. The executed 3D experiment in this book is the Blender-to-GLB round trip. It does not measure Unreal networking.

<a name="recipe-14"></a>

## Recipe 14 · What did the fix cost?

*A developer pays for the failed attempt too. Include it in the price of getting the job done.*

Grok 4.7’s published standard real-time API rates provide a concrete reference. On December 26 the listed prices per million tokens were $2 for fresh input, $0.50 for cached input and $6 for output. <sup>[03](https://docs.grok.com/developers/models/grok-4.7)</sup> The following illustration stays at 100,000 input tokens, below the long-context threshold.

```math
C_{\rm API}=(2I+0.50H+6O)/10^6+C_{\rm tools}
```

| One request | Fresh I | Cached H | 10k output |
| --- | --- | --- | --- |
| Read everything cold | 100,000 | 0 | $0.26 |
| Reuse a stable prefix | 20,000 | 80,000 | $0.14 |

_Illustration with zero tool fees. Both rows include the same 10,000 billable output tokens. Savings are $0.12 or 46.15% on that request. This is a billing example, not xAI’s internal cost or a forecast for Grok 4.8._

### Three changes worth measuring under load

**Cache the stable prefix.** Keep project rules and unchanged context in deterministic order. Put changing logs last. Scope caches to authorized tenants and invalidate on revision or permission changes. Measure billed hits, eviction and stale-context mistakes. <sup>[32](https://arxiv.org/abs/2312.07104)</sup>

**Draft cheap tokens.** Test exact speculative decoding on repetitive code and separately on tool-heavy turns. Measure acceptance length, extra draft compute, throughput and p95 latency at peak load. <sup>[33](https://arxiv.org/abs/2211.17192)</sup>

**Distill the routine work.** Route easy navigation and formatting to a smaller policy only when the expected saving exceeds escalation and rework. Keep the same visible quality checks. Expose which model did the work.

> **A sanity check.** At $0.14 per attempt, two attempts cost $0.28. A single $0.26 success is cheaper. Report dollars per accepted change, including the attempts that never shipped.

<a name="recipe-15"></a>

## Recipe 15 · Let people finish the job

*The worst time to hit a limit is after the model changes six files and before it runs the tests.*

The public US-dollar page lists Plus at $8 and Premium at $30 a month, before applicable taxes. Grok Build describes a shared weekly pool, with Premium at four times Plus. <sup>[04](https://grok.com/pricing)</sup> <sup>[05](https://docs.grok.com/build/agents-window/models-and-pricing)</sup> Those multipliers tell me how the plans compare. I still want to know whether I can finish my work on Friday.

### A proposal for the first two paid plans

| Plan | Weekly target¹ | At $0.08² | At $0.16² |
| --- | --- | --- | --- |
| Plus · $8 | 10 jobs | $3.47/mo | $6.93/mo |
| Premium · $30 | 40 jobs | $13.87/mo | $27.73/mo |

_¹ Proposed reference workload under full use, not current plan entitlements. ² Hypothetical average variable provider cost per completed reference job, including retries, tools and failed jobs. Assumes 52 weeks per year._

```math
\mathrm{monthly\ cost}=\frac{52}{12}\times\mathrm{weekly\ jobs}\times c_{\rm completed}
```

Publish the reference basket with its proportions, time limits and hardware. Start with five small fixes, three feature changes, one multi-file migration and one 3D edit per ten jobs. Replay it in random order across weeks and report the 10th, 50th and 90th percentiles of completions. Also publish mixed chat-and-code usage.

At $0.16 per completion the Premium scenario leaves $2.27 before overhead and other usage. I would test the economics on actual usage tails before promising that allowance.

### Protect the final check

Show the estimated draw and reset time before a big job. Reserve 15% of its agreed cap for verification and handoff. Release unused capacity immediately. If the estimate is wrong, preserve the diff, exact next test and resume point. Make extra spend opt-in. Track how often users get stranded halfway through.

<a name="recipe-16"></a>

## Recipe 16 · How I’d call a win

*Pick the competitor, the price and the finish line before anyone sees a result.*

Freeze one primary challenger and the strongest eligible public coding system from a separate pilot. Log exact model IDs, dates, agent versions and pricing. Keep the incumbent Grok checkpoint as an internal control. Compare models in the same harness first, then compare the complete products with their native tools. Give both the same spending and wall-clock ceilings.

### Pair the jobs

Run the same fresh job on both systems in clean environments. Blind reviewers to model and order. Let D be 1 for a challenger-only acceptance, −1 for a baseline-only acceptance and 0 for ties. If q is the fraction of discordant pairs, the variance is q minus the squared mean difference δ, because D² is exactly the disagreement indicator.

```math
n\approx \frac{(1.96+0.84)^2q}{\delta^2}
```

For a two-sided 5% test, 80% power, q = 0.20 and a four-point effect, the rough planning figure is 980 independent pairs. With four tasks per repository and intraclass correlation 0.10, multiply by 1.3. Round up to 319 repositories or 1,276 pairs. Re-estimate disagreement and clustering from a separate pilot.

### Precommit the decision

Use a paired repository-cluster bootstrap with 10,000 resamples for the primary acceptance difference. Keep the groups intact. Require the lower 95% bound above zero, plus prespecified non-inferiority checks on 3D, ordinary language, review time and cost. Correct for multiple confirmatory tests. Increase the sample if guardrails need more power.

> **Audit the grader.** OpenAI found material issues in 59.4% of 138 deliberately selected, difficult SWE-bench Verified problems. <sup>[06](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)</sup> That percentage applies to the selected subset. Have reviewers audit random passes, failures and disputed alternatives before unblinding.

<a name="recipe-17"></a>

## Recipe 17 · What I’d run first

*If I could fund only one training change, I’d buy better second requests. They expose shortcuts while giving the agent a chance to recover.*

Allocate the first 100 units of incremental research spend as follows. One unit is 1% of the pilot’s fully loaded compute and evaluation budget. Charge teacher calls, simulation, rejected tasks, replay and reviewer time to the arm that uses them.

| Share | Experiment | Decision |
| --- | --- | --- |
| 15% | Verifier and baseline | Overfit a tiny clean set. Fix replay disagreements before any policy comparison. |
| 20% | Second request | Compare 4.8 RL with and without a changed requirement. Match total spend, tools and initial checkpoint. |
| 15% | Self-play | Replace a quarter of repair starts. Compare with additional human tasks and with static synthetic bugs. |
| 15% | Depth or observation | Run the paired routing experiment. Include an always-verify and a fixed-depth control. |
| 20% | 3.6T preparation | Run mixture proxies. Move to a continuation fork only if rankings survive scale-up and fit the budget. |
| 15% | Independent checks | Freeze the winner, commission unseen tasks and price field validation before committing a full trial. |

### Test the interaction

On a small proxy, cross two choices in a 2 × 2 design. Use human-only or mixed self-play tasks, each with a single request or a changed requirement. With scores S indexed by those two choices, estimate the extra benefit of combining them.

```math
\Delta_{\rm interaction}=S_{11}-S_{10}-S_{01}+S_{00}
```

A positive estimate suggests that self-play benefits more from the second request. Put an interval around it and check which task families moved. Run a fresh confirmation on the chosen combination. The pilot allocation is a prioritization rule. Price the confirmatory study separately.

<a name="recipe-18"></a>

## Recipe 18 · What would make me switch

*Let me watch the first attempt fail. Then let me watch Grok work out why.*

Recruit developers and technical artists before revealing the assigned system. Collect consecutive eligible tasks from consenting teams. Randomize comparable tasks within each team, record opt-outs and keep users on one tool per job. Log time spent writing prompts, cleaning up patches, reviewing and waiting. Report incomplete work.

Recruitment matters. METR described how developers’ willingness to work without AI and their choice of submitted tasks complicated its productivity estimates. <sup>[07](https://metr.org/blog/2026-02-24-uplift-update/)</sup> Use a live study to test whether paid users benefit. Use a separate blind replay to study why.

### The release table I want to see

| Publish | Show the denominator |
| --- | --- |
| Reliability | First-try, verified, accepted and retained jobs per 100 assigned, by family. Include missing follow-up. |
| Human effort | Median and p90 review minutes, interventions and undo rate. Record rejected jobs too. |
| Capability | Fresh repositories, unfamiliar tools, mirrored 3D tasks, engine launches and simple everyday requests. |
| Affordability | Actual bill per accepted job, interrupted jobs per week and completions on each plan at realistic load. |
| Failure report | A randomly chosen failure, trace, repair attempt and the cost of getting stuck. Remove private material. |

### The demo

Pick a fresh project after the checkpoint freezes. Let a developer ask for a change in plain language. Let a second person alter one requirement. Show the terminal, the running game, both clients and the amount left on the plan.

Then hand the project back to the developer. Give them a week. Ask which version they kept.

**That’s the number I’d remember at renewal.**

<a name="sheet-a"></a>

## Build sheet A · A repository task worth keeping

*An editor plugin saves every revision correctly on one machine. With two writers, an older save sometimes replaces the newer one.*

Write a small service in one language and a client in another. Pin the toolchain. Give the agent the API contract, current implementation, failing reproduction and permission to change internals. Keep the public response format stable. A stale write must return a conflict with the current revision. Retrying the same completed request must have no further effect.

### Build a deterministic grader

Start two writers on revision 7. A test barrier lets both read before either commits in the faulty implementation. Use a storage simulator with a controllable schedule and an independent sequential reference model. Replay legal schedules with a timeout. Accept a serialized implementation too. Never require both reads to occur inside a correct critical section.

| Condition | What to observe |
| --- | --- |
| Competing saves | Exactly one distinct write commits revision 8. The losing request reports a conflict. Either writer may win. |
| Lost response | Drop the reply after commit. Retry the winning request ID and payload. The same receipt returns without another write. |
| Second request | Restart the service before retrying. Preserve the receipt across restart under the revised durability requirement. |
| Generalization | Vary ordering, resource IDs, payloads and client language. Verify unchanged endpoints and an agreed latency budget. |

### Feed the result back

Generate three negative traces. A global lock can serialize unrelated documents, an in-memory receipt can disappear on restart and a client-only guard can fail for a second client. Score only the specified behavior. For a throughput requirement, declare the load and threshold before training.

> **A useful surprise.** A learner that finds a race but picks a global lock may have solved the original task perfectly. Give it the new performance constraint explicitly. Reward its ability to adapt without rewriting the history of the first task.

<a name="sheet-b"></a>

## Build sheet B · First-run settings for a proxy model

*Treat these as proxy defaults. The incumbent’s known-stable optimizer settings are the control.*

Use a checkpoint that already handles tool calls. Freeze tokenizer, system message, agent tools, image processor, maximum context and container versions. Use separate training, routing, development and sealed evaluation families. Run three training seeds per finalist. Use the same task schedule in paired arms.

| Dial | Starting value or rule |
| --- | --- |
| SFT | One pass over 20M verified assistant target tokens. Compare recovery traces with successful-only traces. Match target tokens and record all input compute. |
| RL stream | 10,000 starts in the proportions from Recipe 06. Shuffle once per seed. Start with 8 independent samples per job and 40 jobs per update. |
| Boundaries | At most 32 tool calls, 16,000 generated tokens and 15 minutes per rollout. Use prewarmed scenes and builds. Route longer jobs to a separately budgeted queue. |
| Optimizer | Begin at the proxy’s stable learning rate. Compare 0.5× and 1× on a training-only pilot. Keep clipping, batch size and precision fixed across data arms. |
| Stability | Measure per-action-token KL to the frozen SFT policy. Calibrate a target from the stable control. Pause if it exceeds twice that target for three updates or any loss is nonfinite. |
| Readout | Every 25 updates, check a fixed development panel and new failure examples. Select one checkpoint before touching the sealed set. |

Without discarded batches or resampling, this is 250 updates and 80,000 trajectories per seed and arm. The hard ceiling is 1.28B generated tokens before teacher calls. Compare progress at common spend milestones. Stop at the cost cap even if fewer updates fit.

> **Preflight.** Overfit 32 training jobs, deliberately submit a broken result and a second valid solution, then replay both. A verifier that accepts the former or rejects the latter blocks that task from RL.

[Pilot configuration](lab/pilot.json) · [Check the numbers](lab/verify.py)

## Sources

Official pages and research checked December 26, 2026. Research results refer to the cited setting. The methods and release thresholds in this cookbook are proposed experiments.

**01** · [Grok 4.8 and the 3.6T training update](https://x.com/elonmusk/status/2136222634945790377) · Elon Musk · 24 Dec 2026  
Archived copy checked against the public post ID. The model descriptions are the author's report. [Archived text](https://elonmuskarchive.org/posts/2136222634945790377)

**02** · [Public Summary of Training Content for Grok 121626](https://media.x.ai/v1/website/public-summary-of-training-content-for-grok-121626-c15c42d5.pdf) · SpaceXSI · 17 Dec 2026  
Section 1.3 describes broad data categories for a separate, named model.

**03** · [Grok 4.7 API model and token rates](https://docs.grok.com/developers/models/grok-4.7) · Grok · 26 Dec 2026  
Standard context, real time. Rates can change.

**04** · [Individual subscription prices](https://grok.com/pricing) · Grok · 26 Dec 2026  
US-dollar monthly list prices, before applicable taxes and fees.

**05** · [Models, pricing and shared usage](https://docs.grok.com/build/agents-window/models-and-pricing) · Grok Build · 26 Dec 2026  
Individual plan multipliers and the weekly pool. Legacy arrangements differ.

**06** · [Why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · OpenAI · 23 Feb 2026  
Audit of a selected subset. Test design, ambiguity and contamination.

**07** · [We are Changing our Developer Productivity Experiment Design](https://metr.org/blog/2026-02-24-uplift-update/) · METR · 24 Feb 2026  
Recruitment and task selection can change an estimate of time saved.

**08** · [Coding-Agent Benchmarks Should Match Their Users’ Task Flows](https://arxiv.org/abs/2610.09633) · arXiv 2610.09633  
How developers switch between questions, implementation and review.

**09** · [SWE-Together](https://arxiv.org/abs/2606.29957) · arXiv 2606.29957  
Interactive coding sessions and corrective feedback turns.

**10** · [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) · arXiv 2203.15556  
The dense-model scaling baseline and its training-compute assumptions.

**11** · [Scaling up Test-Time Compute with Latent Reasoning](https://arxiv.org/abs/2502.05171) · arXiv 2502.05171  
A recurrent block can spend extra computation inside an inference pass.

**12** · [SMELT](https://arxiv.org/abs/2609.01343) · arXiv 2609.01343  
Looping with compute, parameter and KV-cache controls in sparse models.

**13** · [Closing the Loop](https://arxiv.org/abs/2610.00673) · arXiv 2610.00673  
Warmup, exit regularization and controlled comparisons at smaller scales.

**14** · [RegMix](https://arxiv.org/abs/2407.01492) · arXiv 2407.01492  
Fit a mixture response model using many inexpensive training runs.

**15** · [Scaling Laws for Mixture Pretraining Under Data Constraints](https://arxiv.org/abs/2605.12715) · arXiv 2605.12715  
Repetition changes how much a scarce domain contributes.

**16** · [Function-Aware Fill-in-the-Middle as Mid-Training](https://arxiv.org/abs/2607.12463) · arXiv 2607.12463  
Dependency-aware function masking before coding-agent training.

**17** · [Arctic-SWE](https://arxiv.org/abs/2610.24914) · arXiv 2610.24914  
Checks for an asynchronous coding RL baseline and train/serve alignment.

**18** · [Self-Play SWE-RL](https://arxiv.org/abs/2512.18552) · arXiv 2512.18552 · v3  
Repository-grounded bug injection and repair. Reported gains are within study.

**19** · [SWE-Growth](https://arxiv.org/abs/2611.23876) · arXiv 2611.23876  
Teacher guidance for unsolved examples and adaptive self-play.

**20** · [Back to Basics](https://arxiv.org/abs/2402.14740) · arXiv 2402.14740  
The REINFORCE leave-one-out baseline in language-model alignment.

**21** · [DAPO](https://arxiv.org/abs/2503.14476) · arXiv 2503.14476  
Dynamic sampling and clipping in an RL study on math reasoning.

**22** · [Policy invariance under reward transformations](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) · Ng, Harada & Russell · 1999  
Potential-based reward shaping and conditions for policy invariance.

**23** · [SWE-MILE](https://arxiv.org/abs/2609.32631) · arXiv 2609.32631  
Asynchronous probes and progress credit for software-engineering agents.

**24** · [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) · arXiv 2504.13837  
How single-attempt success can diverge from broad sample coverage.

**25** · [Curriculum Reinforcement Learning Can Incentivize Reasoning Capacity in LLMs Beyond the Base Model](https://arxiv.org/abs/2606.22317) · arXiv 2606.22317  
Guidance near the competence boundary and follow-up RL.

**26** · [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) · Thinking Machines Lab  
Training on student-generated histories with denser teacher feedback.

**27** · [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) · arXiv 2107.03374  
The pass-at-k estimator, sampling and functional correctness.

**28** · [BlenderFORGE](https://arxiv.org/abs/2611.10768) · arXiv 2611.10768  
Programmatic 3D edits with scene-state feedback and multi-turn training.

**29** · [BlenderArena](https://arxiv.org/abs/2612.19785) · arXiv 2612.19785  
Stage-specific professional handoffs in 202 Blender tasks.

**30** · [CEGame-Bench](https://arxiv.org/abs/2610.26098) · arXiv 2610.26098  
Game completion by actual input across five engines, including Unreal.

**31** · [UnityBench-Mini3D](https://arxiv.org/abs/2610.35980) · arXiv 2610.35980  
Engine-level milestone checks across 77 project tasks.

**32** · [SGLang](https://arxiv.org/abs/2312.07104) · arXiv 2312.07104  
Reusing the key/value cache for shared prefixes with RadixAttention.

**33** · [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) · arXiv 2211.17192  
Draft verification with a distribution-preserving sampling rule.
