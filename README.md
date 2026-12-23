# Self-training on MNIST ("Teaching Itself")

Notebook: `self_training_mnist.ipynb` (PyTorch, Google Colab, T4 GPU), written from scratch: no semi-supervised libraries, no pretrained weights. Saved results: `results_main.json`, `results_threshold.json`, `results_threshold_2.json`, `plots.png`, `plots_thresholds.png`.

## Summary
With a confidence filter, self-training gave no reliable gain over the 100-label baseline for thresholds up to 0.95, and it hurt at strict thresholds: at tau 0.999 test accuracy was about 14 points below the baseline, even though the accepted labels were about 99% correct. The control (random images with true labels) reached about 0.95, so the data that self-training accepts is the limit, not the training method.

## Setup
- **Data:** MNIST. 100 labelled training images (10 per class), 59,900 treated as unlabelled, 10,000 test images.
- **Model:** small CNN (2 convolution + 2 linear layers), trained from scratch every round: 300 steps, Adam, lr 1e-3, batch 64.
- **Loop (5 rounds):** generate (predict the whole unlabelled pool), verify (keep predictions whose top softmax probability is above tau), commit (add them, with the model's own labels, to the 100 real labels), distill (retrain from scratch).
- **Fixed before any result:** tau = 0.95, 5 rounds, hard labels, all accepted images, no class quotas, real labels in every round. tau = 0.95 was chosen as a common default for confidence filtering, between "accept almost everything" and "accept only the near-certain". It was not tuned on test accuracy. The threshold experiment below tests it.
- **Quarantine:** the true labels of the unlabelled images are used only to measure pseudo-label accuracy (and in the control). They never enter training, the threshold or the stopping rule. The loop stops early only if the model accepts nothing.
- **Seeds:** 0, 1, 2 for every reported number (mean ± sample std). Each seed has a different labelled set and initialisation.

## When self-improvement is possible
Only when verification is better than generation (the generation-verification gap is above 0): then the accepted subset is cleaner than the model's average output. The model sees only its own confidence. Pseudo-label accuracy needs the hidden labels, so only the experimenter can see it.

## Results
**Baseline (round 0, 100 real labels):** test accuracy 0.8017 ± 0.0219.

**Self-training at tau 0.95 against the control** (the control trains on the same number of random unlabelled images, with their TRUE labels):

| Round | Self-training test acc | Pseudo-label acc | Accepted | Control test acc |
|---|---|---|---|---|
| 1 | 0.8151 ± 0.0327 | 0.9166 | 41,566 | 0.9487 ± 0.0020 |
| 5 | 0.8039 ± 0.0537 | 0.8881 | 46,685 | 0.9477 ± 0.0052 |

Self-training gave no reliable gain over the baseline (+1.3 points in round 1, +0.2 in round 5, inside a seed spread of ±3 to ±5 points). The control is about 13 to 14 points higher. It differs from self-training in two ways (all labels correct, and random instead of confident images), so it does not separate wrong labels from the choice of easy images. At tau 0.999 the accepted labels are about 99% correct and the result is the worst of all five, which points to which images are accepted, not only to label errors. Pseudo-label accuracy fell every round at tau 0.95 (0.917 to 0.888) while the number accepted rose, which is consistent with confirmation bias.

**Failure case: the threshold tau** (one variable, five settings, everything else fixed). Round 5, mean of 3 seeds:

| tau | Accepted | Pseudo-label accuracy | Test accuracy |
|---|---|---|---|
| 0.5 | 58,921 | 0.808 | 0.8061 ± 0.0317 |
| 0.8 | 53,021 | 0.844 | 0.8042 ± 0.0357 |
| 0.95 | 46,685 | 0.888 | 0.8039 ± 0.0537 |
| 0.99 | 36,945 | 0.922 | 0.7801 ± 0.0327 |
| 0.999 | 12,705 | 0.989 | 0.6586 ± 0.0297 |

Pseudo-label accuracy rises with tau, but test accuracy does not follow. 0.5, 0.8 and 0.95 are about the baseline (within the seed spread), so the choice of 0.95 did not matter among them. 0.99 is 2 points below the baseline (inside the spread). 0.999 is about 14 points below it, well outside the spread, and it fell in all three seeds (round 0 to round 5: 0.809 to 0.669, 0.777 to 0.625, 0.819 to 0.682).

**Evidence of class skew (section 13, tau 0.999, summed over 3 seeds):** the accepted pool narrows round after round. In round 1 every digit has 4% to 16% of it. In round 3, digit 9 has 29 accepted images and digit 8 has 625. In round 5, digits 5, 8 and 9 have 2, 0 and 0 images, and 28.9% of the pool is digit 0 (12.1% in round 1). At tau 0.95 and 0.99 the skew is milder (for example digit 8's share goes from 7.7% to 5.0% at tau 0.99, and digit 5's from 6.4% to 4.7% at tau 0.95; section 9).

**Likely mechanism:** a very strict filter keeps only what the model is already sure about, so the hard digits drop out of the pseudo-labelled pool and the model mostly retrains on the easy classes. Per-class test accuracy was not measured, so the link between the missing digits and the lower test accuracy is plausible but not proven. Real labels stay in every round, so this is degradation, not full model collapse.

## Prediction
Section 11 was written before running tau 0.8 and tau 0.999 (drafted with Claude's help). **tau 0.8: matched** (accepted 49,857 to 53,021 against 48,000 to 53,000; pseudo-label accuracy 0.868 falling to 0.844 against 0.87 to 0.84; round 5 test accuracy 0.804 against about 0.80). **tau 0.999: direction right, size wrong.** The round-1 accepted count matched (22,503 against 22,000 to 28,000), but it kept shrinking to 12,705. Pseudo-label accuracy rose (0.976 to 0.989) instead of drifting down. Round 5 test accuracy was 0.659, below the predicted 0.75 to 0.78.

## Limitations
- The first threshold runs (0.5, 0.95, 0.99) were done before any prediction was written. The prediction applies only to the later runs (0.8, 0.999).
- One dataset, one small model, a fixed training budget of 300 steps, and 3 seeds, so the spreads are rough.
- GPU runs are not exactly repeatable. Full reruns of the notebook changed the round-5 means (tau 0.99: 0.7614, 0.7709 and 0.7801 in three runs; tau 0.999: 0.6225 and 0.6586), and the same seed gives slightly different curves. The main conclusions held in every run: tau 0.999 was clearly the worst, and the control was far above self-training. The differences among 0.5, 0.8 and 0.95 are within noise and changed order between runs.
- Only the confidence filter was tested. Other verifiers (margin, entropy, ensemble agreement) were not tried.
- The mechanism behind the tau 0.999 drop was not tested directly.
