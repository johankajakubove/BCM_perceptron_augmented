# TODO

Smaller technical fixes. Bigger topics (new math, literature, datasets) are tracked as GitHub issues.

## Bugs that change results
- [ ] q of the first sample in each epoch is never recorded: `if i_train:` should be `if i_train is not None:` (`homeostatic_perceptron.py` and `classic_perceptron.py`, `activation()`)
- [ ] Linear decay (`phi_linear`) stops at 0.0025 instead of reaching 0 — decide what is intended

## Crashes
- [ ] `ClassicPerceptron.save_to_file` / `load_from_file` use `learning_rates_hidden`, which the class doesn't have (`AttributeError`)
- [ ] `ClassicPerceptron.plot_one` calls `plot_changes.plot` without `theta` (`TypeError`)

## Inconsistencies
- [ ] `experiment_classic` returns accuracy 0–1, `experiment_thresholds` returns percent

## Cleanup
- [ ] Delete dead code: `BCM_learning_rates` (`homeostatic_perceptron.py`), `stabilize_thresholds` (both perceptron classes)
- [ ] `make_one_hot` is defined twice in `ClassicPerceptron` and is not a `@staticmethod`; `import json` is unused

## Before adding new datasets
- [ ] Scale the inputs (e.g. mean 0, std 1, fitted on the training data), otherwise the sigmoid saturates
- [ ] Weight history (`weights_in_time_…`) grows with epochs × samples — too much memory for large datasets
- [ ] SoftMax can overflow for large inputs: subtract the maximum before `exp`
- [ ] Minibatches larger than 1 break the delta and q recording
- [ ] The "one mistake" counts only make sense for small test sets

## Math to decide (see the "New math" issue)
- [ ] First decay step: `phi(1)` (current, small jump) or `phi(0)`; exponent 0.4 is fixed
- [ ] q is net input² — classic BCM uses the activity y²
- [ ] Output delta `(labels - output) * output * (1 - output)` is not the exact gradient of either loss (softmax + cross-entropy would be `labels - output`)

## Evaluation
- [ ] Only 15 test samples and one fixed split; theta is chosen on the test set. Consider a validation set, several splits or k-fold

## Speed
- [ ] Run independent training runs in parallel on the CPU cores

## Done
- [x] `np.vectorize` counted weight [0][0] twice per epoch
- [x] Classic perceptron ignored its learning rate (decay switch added)
- [x] Seeds for reproducible runs
- [x] Experiment structure: `datasets.py`, `experiments.py`, `run_iris.py`
- [x] Plot window on every homeostatic run (plot switch, `PLOT_WEIGHT`)
- [x] `phi` used a typed-in 0.4 instead of the starting learning rate
