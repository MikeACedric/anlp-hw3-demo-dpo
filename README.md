# DPO Assignment — Submission

This document contains the deliverables required by the assignment:

1. The completed file `src/dpo_objective.py` (implemented `dpo_loss`).
2. The output of `pytest -q`.
3. The output of the toy experiment.
4. Brief answers to the four questions.

## 1. Implementation

The only student task was to implement `dpo_loss` in `src/dpo_objective.py`. The
implementation:

- Validates `reduction` (raises `ValueError` for anything other than
  `"none"`, `"mean"`, or `"sum"`).
- Reuses `dpo_logits`, which handles `beta` validation, shape checking, and
  scalar/array conversion.
- Uses the numerically stable identity
  `-log(sigmoid(z)) = log(1 + exp(-z)) = np.logaddexp(0, -z)`.
- Applies the requested reduction.

## 2. `pytest -q` output

```text
........                                                                 [100%]
8 passed in 0.07s
```

All 8 tests in `tests/test_dpo_objective.py` pass.

## 3. Toy experiment output

Command:

```bash
python run_experiment.py --data data/toy_preferences.jsonl --beta 0.5
```

Output:

```text
Loaded 12 preference pairs
beta: 0.5
mean DPO loss: 0.6371
preference accuracy from DPO logits: 0.583

Per-example diagnostics:
ex01: logit= 0.350, loss= 0.533, prompt=Explain why RLHF can be unstable.
ex02: logit= 0.250, loss= 0.576, prompt=What is Direct Preference Optimization?
ex03: logit=-0.050, loss= 0.718, prompt=Summarize the main advantage of pairwise preference training.
ex04: logit= 0.400, loss= 0.513, prompt=Why keep a reference policy in DPO?
ex05: logit= 0.300, loss= 0.554, prompt=What does beta control in DPO?
ex06: logit=-0.075, loss= 0.731, prompt=Define a chosen response in preference data.
ex07: logit= 0.300, loss= 0.554, prompt=Explain why scalar reward RL can be difficult for language models.
ex08: logit=-0.150, loss= 0.771, prompt=What is a rejected response?
ex09: logit= 0.350, loss= 0.533, prompt=Why might DPO be easier to implement than PPO-based RLHF?
ex10: logit=-0.125, loss= 0.758, prompt=What is the intuition behind the DPO objective?
ex11: logit=-0.250, loss= 0.826, prompt=What does a negative DPO margin suggest?
ex12: logit= 0.250, loss= 0.576, prompt=How does DPO use preference pairs?
```

## 4. Answers to the questions

### What does a positive DPO logit mean?

It means the current policy favors the chosen response over the rejected
response **more strongly than the reference policy does**. The policy has
already shifted probability mass in the preferred direction for that pair, so
the objective is largely satisfied (low loss) and the example needs little
correction.

### Why does DPO compare the current policy against a reference policy?

The frozen reference model acts as an anchor/regularizer. By measuring only the
**relative change** in log-ratios (policy log-ratio minus reference log-ratio),
DPO rewards moving toward preferred responses without letting the policy drift
arbitrarily far from a sensible language model. Without the reference term, the
model could inflate the chosen response's probability in degenerate ways and
lose general fluency.

### What does the `beta` parameter control?

It scales the log-ratio difference before the sigmoid, controlling how strongly
the objective penalizes deviation from the reference policy. Higher `beta` →
sharper, more aggressive updates and tighter coupling to the reference; lower
`beta` → softer, more permissive updates that allow larger departures from the
reference.

### Pick one low-loss and one high-loss example. Explain the difference.

Using the `--beta 0.5` run above:

- **Low loss — `ex04`** (logit `+0.400`, loss `0.513`): the policy's
  chosen-minus-rejected log-ratio already exceeds the reference's by a clear
  positive margin, so the pair agrees with the preference and the loss is small.
- **High loss — `ex11`** (logit `-0.250`, loss `0.826`): the logit is negative,
  meaning the policy still favors the rejected response too much relative to the
  reference. The objective is unsatisfied, and in real training this example
  would produce a large gradient to push the chosen response up.

The difference comes entirely from the sign and size of the DPO logit: positive
margins push the sigmoid toward 1, giving a small `-log` loss; negative margins
drop the sigmoid below 0.5, giving a larger loss.
