# Lab 13 Exp4: Preference Label Noise Robustness

Status: preliminary single-seed trend sweep.

This experiment tests whether the forward DPO sentiment steering result survives corrupted preference labels. It uses the same working configuration as the Exp1 headline model:

- policy init/reference: `labs/ch11/checkpoints/sft`
- training set: 296 preference pairs
- held-out eval: 100 prompts, greedy decoding, evaluator B
- DPO config: lr `5e-6`, beta `0.1`, 3 epochs, seed 42

The clean anchor is the Exp1 model `dpo_lr5e6`; noisy points are retrained from SFT and evaluated on the same held-out prompts.

## Noise Mechanisms

Two label-noise mechanisms are separated deliberately:

- `flip`: adversarial/systematic noise. A fraction `p` of training pairs has `chosen` and `rejected` swapped. Effective wrong-label rate is approximately `p`.
- `random`: symmetric label noise. A fraction `p` of training pairs is reoriented by a fair coin. Roughly half of selected pairs remain correct by chance, so effective wrong-label rate is approximately `p/2`.

The x-axis in the plot is the nominal noise ratio; the table below also reports the realized effective wrong-label rate.

## Held-Out Curve

Plot: `results/exp4_noise_curve.png`

| mechanism | nominal noise | effective wrong | positive | negative | mean valence | mean words |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.00 | 0.000 | 0.63 | 0.12 | 0.739 | 65.5 |
| flip | 0.10 | 0.101 | 0.58 | 0.12 | 0.710 | 67.0 |
| flip | 0.25 | 0.250 | 0.56 | 0.23 | 0.672 | 65.8 |
| flip | 0.40 | 0.399 | 0.49 | 0.34 | 0.584 | 63.1 |
| flip | 0.50 | 0.500 | 0.53 | 0.27 | 0.616 | 65.0 |
| random | 0.10 | 0.047 | 0.60 | 0.15 | 0.712 | 67.1 |
| random | 0.25 | 0.095 | 0.62 | 0.15 | 0.714 | 66.7 |
| random | 0.40 | 0.209 | 0.50 | 0.19 | 0.631 | 65.3 |
| random | 0.50 | 0.247 | 0.53 | 0.17 | 0.679 | 66.0 |

SFT baseline: positive `0.46`, negative `0.31`, mean valence `0.569`, mean words `61.8`.

## Interpretation

The trend supports the expected distinction between the two noise mechanisms. Systematic flips damage the steering signal faster than symmetric random relabeling at the same nominal ratio, because flip injects about twice as many truly wrong labels.

The clean model has mean valence `0.739`. With `flip@0.25`, mean valence drops to `0.672` and negative rate nearly doubles from `0.12` to `0.23`. By `flip@0.40`, steering has mostly collapsed toward SFT: mean valence is `0.584`, positive rate is `0.49`, and negative rate rises to `0.34`, slightly worse than SFT's `0.31`.

Random noise is less damaging at the same nominal ratio. `random@0.25` has only `0.095` realized wrong-label rate and remains close to the clean DPO result: positive `0.62`, negative `0.15`, mean valence `0.714`. Even `random@0.50` has only `0.247` wrong labels and preserves some steering: positive `0.53`, negative `0.17`, mean valence `0.679`.

The curve is not perfectly monotone. For example, `flip@0.50` rebounds relative to `flip@0.40`, and `random@0.50` rebounds relative to `random@0.40`. This is plausible single-seed noise at 296 training pairs and 100 held-out prompts, not evidence that more noise helps. The robust qualitative result is the earlier collapse of systematic flip noise compared with symmetric random noise.

## Boundary

This is a single-seed trend sweep. It should be reported as a robustness/failure-mode curve, not a finely estimated dose-response law. The held-out sentiment evaluator is the same as Exp1, and format compliance / prompt leak gates were not rerun for each noisy checkpoint. Since the noisy checkpoints are diagnostic failure-battery models rather than candidates for deployment, the main measured outcome here is sentiment steering degradation.

## Artifacts

- Noise injector: `make_noisy_dataset.py`
- Sweep runner: `run_exp4_noise.sh`
- Plot script: `plot_exp4.py`
- Curve: `results/exp4_noise_curve.png`
- Per-point evals: `results/eval_noise_{flip,random}_{0.1,0.25,0.4,0.5}.json`
- Per-point SFT comparisons: `results/compare_noise_{flip,random}_{0.1,0.25,0.4,0.5}.txt`
- Run log with realized corruption rates: `results/exp4_noise.runlog`
