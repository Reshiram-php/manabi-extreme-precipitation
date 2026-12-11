# Matched-Seed MLP-02 Experiment

Generated: 2026-12-08T14:26:28  
Status: **COMPLETE**. Exactly three new MLP-02 fits were run. No X-10 fit was rerun, no other model was trained, and TEST was not accessed.

> **Terminology note:** Internal stage codes were replaced with descriptive experiment names and the report files were renamed. Metrics, protocols, and conclusions are unchanged; hashes were recomputed for the relabeled and renamed files.

## Summary

MLP-02 achieved a three-seed mean validation AP of **0.114430599360** (sample SD 0.000675408398), versus **0.114594099688** (sample SD 0.000370641033) for the existing X-10 runs. The matched mean difference is **-0.000163500328** AP (MLP-02 minus X-10). The absolute difference (0.000163500328) is smaller than the observed seed variability (0.000675408398), and the per-seed direction is not consistent. The matched-seed decision rule branch **2** therefore applies: **MLP-02 is recommended** because it is simpler, smaller and faster.

No statistical significance is claimed. Validation is a single reused set, so these are selection-contaminated descriptive results, not unbiased generalization estimates.

## Protocol and pre-run verification

- Notebook at experiment time: `notebooks/notebook.ipynb`; SHA-256 `f16b026e14f0f5da622467e261e6a1b072eeb80a47134bfe11774a4c519d08a2`.
- Trainer source: MLP expansion code cell 42, SHA-256 `f0f6a941efc93d795c91fb94f3d15385a5f1b547b0104a084458299f9e50fa3e`; setup cell 40, SHA-256 `b19b23b0b4c2101d1233beffc78c24e532f666485ca69f3aa394f72478c87c52`.
- The exact MLP expansion `fit_mlp_expanded` implementation was executed from the notebook source. Only the IPython `%matplotlib inline` line in setup cell 40 was skipped for plain-Python execution; the model and trainer code were not changed.
- Protocol verified as Adam with explicit `weight_decay=0.0`, `BCEWithLogitsLoss(pos_weight=18.99556734494433)`, batch 4096, max 20 epochs, patience 3, improvement tolerance `1e-5`, early stopping on the last 10% of TRAIN rows, best state selected by TRAIN-tail AP, and 6 CPU threads.
- TRAIN `(1,145,786, 7)` and VALIDATION `(228,278, 7)`; `float32` features; `int8` labels; TRAIN positives 57,302; VALIDATION positives 8,508; feature order retained.
- TRAIN features are already `log1p` + TRAIN-fit global z-scored; no additional scaling, deduplication, resampling, label change, feature reorder or class-weight recomputation was performed.
- The matched-seed output directory did not exist before the run. No existing result file was overwritten.
- Exactly three fits were run: MLP-02 seeds 42, 43 and 44. X-10 was read from existing MLP expansion artifacts and was not retrained.

## Frozen MLP-02 configuration

| Item | Value |
|---|---|
| Config ID | MLP-02 |
| Architecture | `(32, 16)` |
| Input features | 7 |
| Hidden activation | ReLU |
| Dropout | `0.0` |
| Output | one logit |
| Optimizer | Adam |
| Learning rate | `3e-4` |
| Weight decay | `0.0` |
| Loss | `BCEWithLogitsLoss` |
| Positive class weight | `18.99556734494433` |
| Batch size | `4096` |
| Maximum epochs | `20` |
| Early-stopping patience | `3` |
| Early-stopping tolerance | `1e-5` |
| Early-stopping data | last 10% of TRAIN rows |
| Best-state selection | AP on the TRAIN tail |
| CPU threads | `6` |
| Seeds | `42`, `43`, `44` |

## Per-seed MLP-02 results

| Seed | Validation AP | Validation ROC-AUC | Validation log-loss | Validation Brier | TRAIN-tail AP | Best epoch | Fit time (s) | Parameters |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.113799887551 | 0.813392540475 | 0.459868818521 | 0.159554809332 | 0.189191680738 | 17 | 17.0 | 801 |
| 43 | 0.114348678956 | 0.813990763070 | 0.473463237286 | 0.163697466254 | 0.190380925139 | 3 | 4.8 | 801 |
| 44 | 0.115143231573 | 0.814134179504 | 0.463466554880 | 0.160898119211 | 0.189836165780 | 11 | 10.9 | 801 |

Fit time covers the training call only and is recorded to 0.1 s, matching the MLP expansion run. Validation was used only after each fit to calculate the metrics above.

## MLP-02 aggregate statistics

| Statistic | Value |
|---|---:|
| Seeds | 42, 43, 44 |
| Mean validation AP | 0.114430599360 |
| Sample standard deviation of AP | 0.000675408398 |
| Minimum validation AP | 0.113799887551 |
| Maximum validation AP | 0.115143231573 |
| Mean validation ROC-AUC | 0.813839161016 |
| Mean validation log-loss | 0.465599536896 |
| Mean validation Brier score | 0.161383464932 |
| Mean TRAIN-tail AP | 0.189802923885 |
| Total fit time | 32.7 s |
| Mean fit time | 10.9 s |
| Parameter count | 801 |

## Matched comparison with X-10

Per-seed validation AP and matched difference:

| Seed | MLP-02 AP | X-10 AP | Difference (MLP-02 - X-10) | Seed favors |
|---:|---:|---:|---:|---|
| 42 | 0.113799887551 | 0.115021750620 | -0.001221863069 | X-10 |
| 43 | 0.114348678956 | 0.114365755782 | -0.000017076826 | X-10 |
| 44 | 0.115143231573 | 0.114394792661 | +0.000748438912 | MLP-02 |
| **Mean** | **0.114430599360** | **0.114594099688** | **-0.000163500328** | X-10 has higher mean |

Aggregate comparison:

| Metric | MLP-02 | X-10 |
|---|---:|---:|
| Seeds | 42, 43, 44 | 42, 43, 44 |
| Mean validation AP | 0.114430599360 | 0.114594099688 |
| Sample SD of AP | 0.000675408398 | 0.000370641033 |
| Minimum validation AP | 0.113799887551 | 0.114365755782 |
| Maximum validation AP | 0.115143231573 | 0.115021750620 |
| Mean ROC-AUC | 0.813839161016 | 0.814354272725 |
| Mean log-loss | 0.465599536896 | 0.460774600506 |
| Mean Brier | 0.161383464932 | 0.160198186835 |
| Mean TRAIN-tail AP | 0.189802923885 | not preserved in MLP expansion artifacts |
| Total / mean fit time | 32.7 s / 10.9 s | 276.3 s / 92.1 s |
| Parameter count | 801 | 3137 |
| Fit-time source | matched-seed new fits | MLP expansion: seed 42 Round A reuse + seeds 43/44 Round B new fits |

X-10 per-seed fit times are 103.5 s, 99.1 s and 73.7 s for seeds 42, 43 and 44. X-10 per-seed ROC-AUC, log-loss and Brier values for seeds 43/44 were not preserved in the existing MLP expansion artifacts, so the secondary X-10 comparison uses its three-seed means; X-10 was not retrained to recover them.

## Decision rule application

- Primary metric: mean validation AP across seeds 42, 43, 44.
- Mean AP difference (MLP-02 minus X-10): `-0.000163500328`.
- Observed seed variability, operationalized as the larger of the two sample standard deviations: `0.000675408398` (MLP-02 SD `0.000675408398`; X-10 SD `0.000370641033`).
- Absolute mean difference `0.000163500328` is smaller than the observed seed variability; therefore the higher mean alone is not sufficient evidence for selection.
- Per-seed direction is inconsistent: X-10 wins seed 42, X-10 wins seed 43, MLP-02 wins seed 44.
- matched-seed rule branch **2** applies: the difference is smaller than observed seed variability and the per-seed results do not consistently favor one candidate, so prefer the simpler, smaller, faster model.
- **Recommended final MLP architecture: MLP-02**, hidden `(32, 16)`, dropout `0.0`, weight decay `0.0`, learning rate `3e-4`.
- This recommendation is descriptive. No statistical significance is claimed, and validation scores are not unbiased generalization estimates.

## Warnings, deviations and verification notes

- No training failures or technical reruns occurred; exactly three MLP-02 fits were completed.
- MLP-02 seed 42 exactly reproduced the existing architecture-equivalent X-03 seed-42 validation metrics, and MLP-02 seed 44 exactly reproduced the original MLP-02 seed-44 validation AP. This is consistent with the shared MLP expansion protocol and supports that the frozen configuration was executed as specified.
- X-10 was not rerun. Its per-seed AP values and aggregate metrics were read from existing MLP expansion CSVs; its seed 43/44 fit times and best epochs were read from saved notebook outputs.
- X-10 per-seed ROC-AUC, log-loss and Brier values for seeds 43/44, and X-10 TRAIN-tail AP values, are not present in the existing artifacts. They were not recomputed because retraining X-10 is prohibited.
- Fit times are CPU-load dependent and are recorded to 0.1 s for comparability with the MLP expansion run.
- Both candidates are class-weighted. Log-loss and Brier are not calibrated probabilities; they are compared only as weighted-model diagnostic metrics.
- The TRAIN-tail early-stopping AP assumes chronological TRAIN ordering, and the single reused VALIDATION set makes all selection metrics optimistic. No statistical test is implied or performed.

## Output files

| File | Bytes | SHA-256 |
|---|---:|---|
| `mlp02_per_seed_results.csv` | 1029 | `b2054e87f22184ad5781faf550eb13f2629b210dd51f70680b594511f502f965` |
| `mlp02_per_seed_results.json` | 2867 | `ed878afb9a0a5450da0676a3db4d7cc2865ed963e96d2ab48b3c451af8f23479` |
| `mlp02_aggregate.csv` | 392 | `b2d271608436d67f65bd1f50c4dfc75f2682ecaf3425503ee5830dba5f587984` |
| `mlp02_vs_x10_comparison.csv` | 855 | `cc6a8509a8fd849c5c81ab334c6f678e36eaa311a06104f61518a1adb1e06870` |
| `mlp02_vs_x10_comparison.json` | 2740 | `0036b0be6a8dc1f99652e979a02027e031a531fbb292f7bf95d75ef6d6143e8b` |
| `mlp02_vs_x10_report.md` | this file | recorded in `mlp02_vs_x10_manifest.json` |
| `mlp02_vs_x10_manifest.json` | regenerated after this report | reported in the final response |

## Confirmations

- **TEST was not accessed.** Only `data/processed/train/train.npz` and `data/processed/validation/validation.npz` were loaded.
- **No historical experiment artifacts were modified during the experiment.** Writes were confined to the new matched-seed directory. At experiment time, the notebook SHA-256 was `f16b026e14f0f5da622467e261e6a1b072eeb80a47134bfe11774a4c519d08a2`.
- No X-10 model was retrained; no other model was trained; no model was serialized; no final training pipeline, API, Docker or deployment work was started.
- No packages were installed, no Git commands were run, no notebook structure was changed, and no second notebook was created.
- The matched-seed stop condition is satisfied: training, comparison and report are complete.

## Unresolved issues

- None affecting this experiment. The recommended MLP-02 architecture is selected only under the matched-seed descriptive decision rule; future serialization, final training and deployment remain explicitly out of scope and require separate authorization.
