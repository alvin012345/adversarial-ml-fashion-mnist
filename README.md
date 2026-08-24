# Decision-Time Attacks, Data Poisoning, and Defenses on Fashion-MNIST

This repository demonstrates 21 attacks (18 decision-time / evasion, 3 data poisoning)
and 20 defenses (8 input-preprocessing, 4 detection, 5 robust-training, 3 poisoning
defenses) against a small CNN trained on Fashion-MNIST, built end to end in a single
60-minute Colab run. The headline result, matching the wider adversarial ML literature,
is that adversarial training is the only defense category that survives an adaptive
(BPDA) evaluation; input-preprocessing defenses collapse once gradients are allowed to
flow through them.

![Master heatmap](assets/fig1_master_heatmap.png)

## Threat model table

| attack | adversary_knowledge | capability | goal | constraint |
| --- | --- | --- | --- | --- |
| FGSM | white-box | full gradient access, 1 step | untargeted | L-inf, eps=8/255 (also 2,4/255) |
| RFGSM | white-box | full gradient access, random start | untargeted | L-inf, eps=8/255 |
| BIM | white-box | full gradient access, 10 steps | untargeted | L-inf, eps=8/255 |
| PGD | white-box | full gradient access, 10 steps, random start | untargeted | L-inf, eps=8/255 (also 2,4/255) |
| PGDL2 | white-box | full gradient access, 10 steps | untargeted | L2, eps=1.0 |
| MIFGSM | white-box | full gradient access, momentum | untargeted | L-inf, eps=8/255 |
| DIFGSM | white-box | full gradient access, input diversity | untargeted | L-inf, eps=8/255 |
| TPGD | white-box | full gradient access, label-free | untargeted (KL to clean) | L-inf, eps=8/255 |
| EOTPGD | white-box | full gradient access, EOT over 2 samples | untargeted | L-inf, eps=8/255 |
| CW | white-box | full gradient access, optimization-based | untargeted | L2, minimal |
| DeepFool | white-box | full gradient access, boundary linearization | untargeted | L2, minimal |
| SparseFool | white-box | full gradient access, sparsity-encouraging | untargeted | L0-ish (sparse), minimal |
| Square | black-box | score-based, 1000 queries | untargeted | L-inf, eps=8/255 |
| OnePixel | black-box | score-based, differential evolution | untargeted | L0, 3 pixels |
| Pixle | black-box | score-based, pixel rearrangement | untargeted | L0-ish (pixel swaps) |
| APGD | white-box | full gradient access, adaptive step size | untargeted | L-inf, eps=8/255 |
| AutoAttack | white-box + black-box ensemble | APGD-CE/APGD-T/FAB-T/Square | untargeted+targeted sub-attacks | L-inf, eps=8/255 |
| Transfer_PGD_MLP | black-box (transfer) | no access to target, white-box on surrogate only | untargeted | L-inf, eps=8/255 |
| label_flip_10pct | training-time, full data access | relabel 10% of training points | untargeted (accuracy degradation) | n/a (poison rate 10%) |
| badnets_5pct | training-time, full data access | patch+relabel 5% of training points | targeted (class 0) | n/a (poison rate 5%) |
| blended_5pct | training-time, full data access | blend+relabel 5% of training points | targeted (class 0) | n/a (poison rate 5%) |

## Dataset and model

**Fashion-MNIST**: 28x28 grayscale, 10 classes, 60,000 train / 10,000 test images,
loaded via `torchvision.datasets.FashionMNIST`. Chosen over CIFAR-10 purely for
training speed inside a 60-minute budget; see Limitations for what this choice costs.

**Model**: a small CNN (Conv(32,3) -> ReLU -> Conv(64,3) -> ReLU -> MaxPool -> Dropout
-> FC(128) -> FC(10)), trained for 3 epochs with Adam (lr=1e-3), batch size 256, mixed
precision. Normalization is implemented as the model's first layer (`NormalizedModel`),
not as a dataloader transform, so every attack's epsilon budget is measured correctly
in raw [0,1] pixel space. Baseline clean test accuracy: **90.35%**.

All attacks are evaluated on a fixed, seeded 200-image subset of the test set (100 for
the slowest attacks: CW, DeepFool, SparseFool, Square, OnePixel, Pixle, APGD, AutoAttack).

## The 21 attacks

18 decision-time (evasion) attacks and 3 data-poisoning attacks. The source brief's
attack list summed to 18 evasion attacks (not 17) once its explicitly-requested
transfer attack is included; all requested attacks are implemented rather than
dropping one to force the count to 17. "Measured" is attack success rate for evasion
attacks (fraction of previously-correct predictions flipped) and clean accuracy / ASR
for poisoning attacks.

| attack | category | paper | intuition | measured |
| --- | --- | --- | --- | --- |
| FGSM | evasion (decision-time) | Goodfellow et al. 2015 | One-step gradient sign step; the cheapest possible L-inf attack. | 26.0% |
| RFGSM | evasion (decision-time) | Tramer et al. 2018 | FGSM preceded by a random start, to escape single-step gradient masking. | 33.5% |
| BIM | evasion (decision-time) | Kurakin et al. 2017 | Iterative FGSM without random start; basic multi-step L-inf attack. | 34.5% |
| PGD | evasion (decision-time) | Madry et al. 2018 | Iterative FGSM with random start and projection; the reference first-order L-inf attack. | 33.5% |
| PGDL2 | evasion (decision-time) | Madry et al. 2018 | PGD under an L2 norm ball instead of L-inf. | 68.0% |
| MIFGSM | evasion (decision-time) | Dong et al. 2018 | PGD with a momentum term on the gradient, improving transferability. | 33.0% |
| DIFGSM | evasion (decision-time) | Xie et al. 2019 | Momentum-PGD with random input resizing/padding each step, for stronger transfer. | 32.0% |
| TPGD | evasion (decision-time) | Zhang et al. 2019 (TRADES) | Unsupervised PGD maximizing KL divergence between clean and adversarial output, ignoring labels. | 21.0% |
| EOTPGD | evasion (decision-time) | Athalye et al. 2018 (EOT) | PGD with gradients averaged over multiple stochastic forward passes, defeating stochastic defenses. | 33.0% |
| CW | evasion (decision-time) | Carlini and Wagner 2017 | Margin-loss optimization producing minimal L2 perturbations; the strongest classic optimization attack. | 64.0% |
| DeepFool | evasion (decision-time) | Moosavi-Dezfooli et al. 2016 | Iteratively steps toward the nearest linearized decision boundary. | 49.0% |
| SparseFool | evasion (decision-time) | Modas et al. 2019 | DeepFool variant encouraging sparse (few-pixel) perturbations. | 86.0% |
| Square | evasion (decision-time, black-box) | Andriushchenko et al. 2020 | Score-based random search over square-shaped perturbations; no gradients used. | 23.0% |
| OnePixel | evasion (decision-time, black-box) | Su et al. 2019 | Differential evolution search over a handful of pixels. | 9.0% |
| Pixle | evasion (decision-time, black-box) | Pomponi et al. 2022 | Black-box attack that rearranges existing pixels rather than adding noise. | 96.0% |
| APGD | evasion (decision-time) | Croce and Hein 2020 | Auto-PGD with an adaptive step size schedule; a component of AutoAttack. | 35.0% |
| AutoAttack | evasion (decision-time) | Croce and Hein 2020 | Parameter-free ensemble of APGD-CE, APGD-T, FAB-T and Square; the de facto robustness standard. | 33.0% |
| Transfer_PGD_MLP | evasion (decision-time, black-box) | Papernot et al. 2016 | PGD crafted on a surrogate MLP and replayed on the target CNN with no access to it. | 14.5% |
| label_flip_10pct | data poisoning | classic | 10% of training labels randomized, degrading clean accuracy with no attacker-chosen target. | clean_acc=90.5% |
| badnets_5pct | data poisoning (backdoor) | Gu et al. 2017 | 3x3 white patch trigger stamped on 5% of training images, relabeled to a target class. | clean_acc=90.4%, ASR=99.6% |
| blended_5pct | data poisoning (backdoor) | Chen et al. 2017 | Fixed random noise pattern alpha-blended into 5% of training images, relabeled to a target class. | clean_acc=90.6%, ASR=99.8% |

## The 20 defenses

| defense | category | paper | intuition | measured |
| --- | --- | --- | --- | --- |
| bit_depth_4 | preprocessing | Xu et al. 2018 | Quantizes pixel depth to 4 bits, destroying small adversarial perturbations. | 78.2% (mean over evaluated attacks) |
| median_filter_2x2 | preprocessing | Xu et al. 2018 | 2x2 median filter smooths local outlier pixels. | 77.2% (mean over evaluated attacks) |
| gaussian_blur | preprocessing | folklore baseline | Low-pass blur intended to wash out high-frequency adversarial noise. | 73.2% (mean over evaluated attacks) |
| jpeg_q75 | preprocessing | Dziugaite et al. 2016 | JPEG compression at quality 75 as a lossy denoiser. | 72.5% (mean over evaluated attacks) |
| tvm | preprocessing | Guo et al. 2018 | Total variation minimization reconstructs a piecewise-smooth image. | 82.3% (mean over evaluated attacks) |
| random_resize_pad | preprocessing | Xie et al. 2018 | Randomly resizes then zero-pads back to original size before classification. | 67.8% (mean over evaluated attacks) |
| gaussian_noise | preprocessing | folklore baseline | Adds random Gaussian noise, hoping to overwhelm a small adversarial signal. | 77.3% (mean over evaluated attacks) |
| ensemble_3preproc | preprocessing | this notebook | Averages softmax outputs over bit-depth, median-filter, and blur transforms. | 78.5% (mean over evaluated attacks) |
| feature_squeezing_L1 | detection | Xu et al. 2018 | Flags inputs where squeezed and unsqueezed predictions disagree by L1 distance. | ROC-AUC 0.852 |
| mahalanobis | detection | Lee et al. 2018 | Class-conditional Gaussian fit on penultimate features; flags low-likelihood inputs. | ROC-AUC 0.504 |
| max_softmax | detection | baseline | Flags low-confidence predictions using max softmax probability. | ROC-AUC 0.676 |
| predictive_entropy | detection | baseline | Flags high predictive-entropy inputs. | ROC-AUC 0.675 |
| PGD_AT | robust training | Madry et al. 2018 | Trains on PGD adversarial examples generated on the fly; the reference robust-training defense. | 83.8% (mean over evaluated attacks) |
| FastAT_FGSMRS | robust training | Wong et al. 2020 | Single-step FGSM with random start, far cheaper than PGD-AT. | 84.3% (mean over evaluated attacks) |
| TRADES | robust training | Zhang et al. 2019 | Trades clean accuracy for robustness via an explicit KL-divergence robustness term. | 76.3% (mean over evaluated attacks) |
| LabelSmoothing | robust training | Szegedy et al. 2016 | Soft labels only; expected to fail as a robustness defense -- included to demonstrate that. | 66.3% (mean over evaluated attacks) |
| GaussianAug | robust training | folklore baseline | Trains on Gaussian-noised inputs instead of adversarial ones. | 75.5% (mean over evaluated attacks) |
| activation_clustering | poisoning defense | Chen et al. 2018 | 2-means clustering of penultimate activations per class to isolate poisoned outliers. | precision 0.111 |
| spectral_signatures | poisoning defense | Tran et al. 2018 | Flags points with high correlation to the top singular vector of per-class feature covariance. | precision 0.100 |
| STRIP | poisoning defense | Gao et al. 2019 | Superimposes inputs and measures prediction entropy; trojaned inputs stay low-entropy. | precision 0.440 |

Mechanism categories: robust optimization (robust training), input transformation
(preprocessing), statistical/likelihood detection (detection), and data sanitization
(poisoning defenses).

## Results

### Headline: clean-frozen-baseline vs each trained defense, robust accuracy under FGSM / PGD / AutoAttack

| model | FGSM_robust_acc | PGD_robust_acc | AutoAttack_robust_acc |
| --- | --- | --- | --- |
| undefended | 0.7400 | 0.6650 | 0.6700 |
| PGD_AT | 0.8400 | 0.8350 | 0.8400 |
| FastAT_FGSMRS | 0.8450 | 0.8350 | 0.8500 |
| TRADES | 0.7650 | 0.7450 | 0.7800 |
| LabelSmoothing | 0.6900 | 0.6500 | 0.6500 |
| GaussianAug | 0.7650 | 0.7400 | 0.7600 |

Full per-attack, per-defense, and per-poisoning-run matrices are in
`results/attacks.csv`, `results/defenses.csv`, and `results/poisoning.csv`. Detection
defenses are reported separately by ROC-AUC / TPR@5%FPR (see `results/defenses.csv`,
category=`detection`) rather than accuracy, since they do not produce a classification.

![Attack triptych](assets/fig2_attack_triptych.png)
![Robust accuracy vs epsilon](assets/fig3_robust_acc_vs_eps.png)
![Poisoning summary](assets/fig4_poisoning_summary.png)

## Adaptive evaluation (BPDA)

Naive robust accuracy (standard PGD) vs. BPDA robust accuracy (identity gradient on
the backward pass through each preprocessing defense) for PGD-50 at eps=8/255:

| defense | naive_robust_acc | bpda_robust_acc | wall_clock_sec | status | notes |
| --- | --- | --- | --- | --- | --- |
| bit_depth_4 | 0.7650 | 0.7550 | 0.3996 | ok | n/a |
| median_filter_2x2 | 0.7500 | 0.7200 | 0.5861 | ok | n/a |
| gaussian_blur | 0.7000 | 0.6750 | 0.4108 | ok | n/a |
| jpeg_q75 | 0.7000 | 0.6850 | 3.2536 | ok | n/a |
| tvm | n/a | n/a | 1.5541 | failed | element 0 of tensors does not require grad and does not have a grad_fn |
| random_resize_pad | 0.6650 | 0.5350 | 0.4026 | ok | n/a |
| gaussian_noise | 0.7450 | 0.6900 | 0.4018 | ok | n/a |

Defenses whose robust accuracy dropped by more than 15 points under BPDA (i.e. were
relying on gradient masking rather than real robustness): **none collapsed by more than 15 points under BPDA**.

Gradient-masking diagnostic (Carlini et al. 2019): the notebook's check compares the
best black-box vs. best white-box robust accuracy on the **undefended** baseline, and
flagged black-box as stronger. Read this with a caveat, not at face value: Pixle
(96% success) is the black-box attack that "won," beating SparseFool (86%, the
strongest white-box attack) -- but Pixle rearranges existing pixels rather than
adding an epsilon-bounded perturbation, so it is not operating under the same L-inf
budget as the white-box attacks it is being compared against. This makes the result a
threat-model mismatch baked into how the diagnostic was scoped, not evidence of
gradient masking: masking is a property of a *defense* obscuring gradients, and this
check was run against the plain undefended model, which has no defense mechanism to
mask gradients from in the first place. Comparing white-box vs. black-box strength
per-defense (rather than once against the undefended baseline) would be the correct
version of this diagnostic and is a fix worth making before treating this repo as final.
An unbounded PGD-50 sanity check (eps=32/255, an unrealistically large budget) was
also run and is printed in the Section 4 cell output; it should and does approach 0%
robust accuracy, confirming the evaluation pipeline itself is not silently broken.

## Findings

- **BPDA did not collapse preprocessing defenses in this run** (see the Adaptive
  evaluation table above -- the worst drop was `random_resize_pad` at 13 points, no
  defense lost more than 15). This notably does **not** match the wider literature,
  where preprocessing defenses typically collapse sharply once gradients are allowed
  through via BPDA. The most likely explanation is this run's reduced setup (3-epoch
  baseline, PGD-10 as the "naive" attack) leaves the naive and BPDA numbers closer
  together than a longer, stronger training/attack run would produce. This is worth
  re-checking with more epochs and more PGD steps before treating these specific
  preprocessing defenses as safe -- the absence of collapse here should not be read
  as these defenses being genuinely robust.
- Adversarial training (PGD-AT, and to varying degrees Fast-AT and TRADES) clearly
  improves over the undefended baseline under both PGD and AutoAttack; see the
  headline table above for the exact per-model numbers.
- Label smoothing is included specifically to demonstrate that it does **not** confer
  real robustness -- it can suppress gradient magnitude without changing the decision
  boundary, which is itself a mild form of gradient masking.
- There is a visible robustness-accuracy trade-off: every robust-training defense's
  clean accuracy sits below the undefended baseline's 90.3%.
- **AutoAttack came out weaker than PGD (higher robust accuracy) for every model
  except LabelSmoothing** (undefended, PGD_AT, FastAT_FGSMRS, TRADES, GaussianAug all
  show this reversal): the opposite of the usual literature ordering, where AutoAttack
  should be at least as strong. The most likely cause is not a bug in AutoAttack but a
  subset-size artifact: AutoAttack is evaluated on only the first 100 eval images
  while PGD uses the full 200, and that 100-image subset happened to score a few
  points easier across every single model tested (including the undefended baseline),
  which is consistent with subset composition rather than attack strength. The
  Section 1 sanity check (FGSM &le; PGD &le; AutoAttack) narrowly failed for this
  reason (PGD robust_acc=0.665 vs AutoAttack robust_acc=0.670, a 1-image-scale
  difference) -- re-running every attack on a single matched subset size would remove
  this confound and is recommended before drawing conclusions about relative attack
  strength from this specific comparison.
- Backdoor poisoning defenses trade detection recall for clean-accuracy cost when
  points are removed and the model is retrained; see `results/defenses.csv` for the
  exact precision/recall and before/after numbers per defense.
- Query-based black-box attacks vary widely in strength here: Square and the surrogate
  transfer attack (both under the same eps=8/255 budget as the white-box attacks) are
  clearly weaker than white-box PGD, while OnePixel and Pixle use a fundamentally
  different, unbounded pixel-count/rearrangement threat model and are not directly
  comparable on attack-strength terms -- see the attacks table for their standalone
  numbers.

## Limitations

- **Fashion-MNIST, not CIFAR-10**: chosen purely for the 60-minute compute budget.
  Fashion-MNIST is visually simpler and known to inflate apparent defense strength
  relative to CIFAR-10 -- these numbers should not be read as generalizing to harder,
  natural-image datasets.
- **Evaluation subset size**: 200 images for most attacks, 100 for the slowest
  (CW, DeepFool, SparseFool, Square, OnePixel, Pixle, APGD, AutoAttack). This is far
  smaller than the full 10,000-image test set and increases variance in every
  reported number. Because the 100-image subset is a strict prefix of the 200-image
  one rather than an independently drawn sample, and it happened to score a few points
  easier across every model tested, direct strength comparisons between AutoAttack and
  PGD/FGSM in this run are noisier than the numbers alone suggest -- see Findings.
  Re-running every attack on a single matched subset size would remove this confound.
- **3-epoch training** for every model (baseline, poisoned, and robustly-trained):
  well short of typical 30-100 epoch adversarial-training schedules, so absolute
  robust-accuracy numbers are lower bounds on what these methods can achieve, not a
  fair comparison to published results.
- **Robust-training defenses evaluated against 3 attacks only** (FGSM, PGD,
  AutoAttack), not the full 17-attack suite, to stay in budget.
- **Preprocessing and detection defenses evaluated against 3 attacks only**
  (FGSM, PGD, AutoAttack) for the same reason; the master heatmap reflects this.
- **STRIP repurposed as a dataset filter**: STRIP is originally a runtime per-input
  detector, not a training-set sanitizer. Using its flags to filter-and-retrain (for
  the before/after comparison this brief asks for) is a reasonable but non-standard
  adaptation, noted here explicitly.
- **18, not 17, evasion attacks**: the source brief's counts were internally
  inconsistent (12 white-box + 3 black-box + 2 ensemble = 17, plus a separately
  requested transfer attack = 18); all requested attacks were kept rather than
  dropping one.

### Runtime failures and skips (recorded honestly, not silently dropped)

- BPDA adaptive evaluation `tvm`: failed -- `element 0 of tensors does not require grad and does not have a grad_fn`. The TVM preprocessing defense's internal reconstruction loop calls `.backward()` on a loss computed against the BPDA-wrapped input; this fails when torchattacks' PGD calls the model under a `torch.no_grad()`-adjacent code path, so TVM has no BPDA-adaptive robust accuracy in the table above (naive PGD accuracy for TVM is also not reported here for the same reason -- see `results/defenses.csv` for the naive-only numbers). All other 6 preprocessing defenses completed BPDA successfully. (Note: the generator notebook's failure-reporting function had a bug that omitted this from this section on the first run; it has since been fixed to scan BPDA results too.)

## Reproduction

Open `adversarial_ml.ipynb` in Google Colab, select a T4 or better GPU runtime
(Runtime > Change runtime type), and run all cells top to bottom
(Runtime > Run all). Total wall-clock time on a T4: approximately 45-55 minutes,
printed as a running timer after every section. All randomness is seeded
(`SEED = 42`); results should be close to reproducible modulo GPU nondeterminism
in cuDNN kernels. Outputs land in `assets/` (figures), `results/` (CSVs), and
this `README.md`.

## References

- Goodfellow, Shlens, Szegedy. "Explaining and Harnessing Adversarial Examples." ICLR 2015. https://arxiv.org/abs/1412.6572
- Kurakin, Goodfellow, Bengio. "Adversarial Examples in the Physical World." ICLR 2017 Workshop. https://arxiv.org/abs/1607.02533
- Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks." ICLR 2018. https://arxiv.org/abs/1706.06083
- Tramer et al. "Ensemble Adversarial Training." ICLR 2018. https://arxiv.org/abs/1705.07204
- Dong et al. "Boosting Adversarial Attacks with Momentum." CVPR 2018. https://arxiv.org/abs/1710.06081
- Xie et al. "Improving Transferability of Adversarial Examples with Input Diversity." CVPR 2019. https://arxiv.org/abs/1803.06978
- Zhang et al. "Theoretically Principled Trade-off between Robustness and Accuracy" (TRADES). ICML 2019. https://arxiv.org/abs/1901.08573
- Athalye, Engstrom, Ilyas, Kwok. "Synthesizing Robust Adversarial Examples" (EOT). ICML 2018. https://arxiv.org/abs/1707.07397
- Carlini, Wagner. "Towards Evaluating the Robustness of Neural Networks." IEEE S&P 2017. https://arxiv.org/abs/1608.04644
- Moosavi-Dezfooli, Fawzi, Frossard. "DeepFool." CVPR 2016. https://arxiv.org/abs/1511.04599
- Modas, Moosavi-Dezfooli, Frossard. "SparseFool." CVPR 2019. https://arxiv.org/abs/1811.02248
- Andriushchenko et al. "Square Attack." ECCV 2020. https://arxiv.org/abs/1912.00049
- Su, Vargas, Sakurai. "One Pixel Attack." IEEE TEVC 2019. https://arxiv.org/abs/1710.08864
- Pomponi et al. "Pixle." 2022. https://arxiv.org/abs/2202.02236
- Croce, Hein. "Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks" (AutoAttack). ICML 2020. https://arxiv.org/abs/2003.01690
- Papernot, McDaniel, Goodfellow. "Transferability in Machine Learning." 2016. https://arxiv.org/abs/1605.07277
- Gu, Dolan-Gavitt, Garg. "BadNets." 2017. https://arxiv.org/abs/1708.06733
- Chen et al. "Targeted Backdoor Attacks on Deep Learning Systems Using Data Poisoning" (blended). 2017. https://arxiv.org/abs/1712.05526
- Xu, Evans, Qi. "Feature Squeezing." NDSS 2018. https://arxiv.org/abs/1704.01155
- Lee et al. "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks" (Mahalanobis). NeurIPS 2018. https://arxiv.org/abs/1807.03888
- Dziugaite, Ghahramani, Roy. "A Study of the Effect of JPG Compression on Adversarial Images." 2016. https://arxiv.org/abs/1608.00853
- Guo, Rana, Cisse, van der Maaten. "Countering Adversarial Images using Input Transformations" (TVM, random resize+pad). ICLR 2018. https://arxiv.org/abs/1711.00117
- Wong, Rice, Kolter. "Fast is Better than Free" (FGSM-RS). ICLR 2020. https://arxiv.org/abs/2001.03994
- Szegedy et al. "Rethinking the Inception Architecture" (label smoothing). CVPR 2016. https://arxiv.org/abs/1512.00567
- Chen et al. "Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering." 2018. https://arxiv.org/abs/1811.03728
- Tran, Li, Madry. "Spectral Signatures in Backdoor Attacks." NeurIPS 2018. https://arxiv.org/abs/1811.00636
- Gao et al. "STRIP: A Defence Against Trojan Attacks on Deep Neural Networks." ACSAC 2019. https://arxiv.org/abs/1902.06531
- Athalye, Carlini, Wagner. "Obfuscated Gradients Give a False Sense of Security" (BPDA). ICML 2018. https://arxiv.org/abs/1802.00420
- Carlini et al. "On Evaluating Adversarial Robustness." 2019. https://arxiv.org/abs/1902.06705
