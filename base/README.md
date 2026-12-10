# Base detectors for mixed prose

[Score a passage](https://lalten.org/prose/) · [Paper](https://lalten.org/quomodoc/docs/supervised-learning-for-ai-prose-detection) · [Samples and splits](../large/README.md#samples-and-training)

The **Base genre experts** combine the two Wizard Boxer v3 detectors with an independent, frozen ModernBERT-base embedding. For a passage of unknown origin the only input is its text. The model infers the genre and adjusts the regression coefficients when the wording resembles a training genre.

## Score a passage

From the repository root, run any of the following commands with UTF-8 text on standard input.

```sh
uv run --extra neural python -m base < passage.txt
uv run --extra neural python -m base --model recht < passage.txt
uv run --extra neural python -m base --model continued < passage.txt
uv run --extra neural python -m unittest base.test_base
```

The first command returns the app’s three scores for Base experts, pooled logit and Recht v3. Each has a calibrated probability, a preset cutoff and a flag. The other two commands load only one encoder. CPU is the default. Pass `--device cuda` to use CUDA. For repeated scoring, initialize `from base import Detector` and reuse `score = Detector()` across calls to `score(text)`.

The scorer checks the hashes of the [v3 weights](https://github.com/benjamin-recht/wizard-boxer/releases/tag/v0.3.1), [frozen encoder](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) and [continued checkpoint](https://github.com/apoorvalal/wizard-boxer/releases/tag/base-v3) before loading the requested model. The frozen checkpoint uses the Hugging Face cache. The other downloads use `WIZARD_BOXER_CACHE`, which defaults to `~/.cache/wizard-boxer`. The fitted heads are in [heads.npz](heads.npz). The tokenizer and genre classifier are shared with [Large](../large/).

## Results

The mixed test contains 18,904 passages, including light edits. AUC, recall and false-positive rates give each of eight domains equal weight. The cap column uses one cutoff per model to maximize mean recall at a mean false-positive rate of at most 1%. Preset cutoffs use a separate sample of human passages.

| Model | Mean AUC | Recall at cap | Preset recall | Preset FPR |
|:--|--:|--:|--:|--:|
| Recht v3 | .889 | 29.1% | 32.5% | 1.39% |
| Pooled logit | .882 | 41.3% | 54.9% | 2.91% |
| Genre experts | .902 | 44.8% | 57.3% | 2.27% |
| Continued v3 | .897 | 43.2% | 46.8% | 1.37% |

At 12 false alarms among 1,250 scientific passages, the experts detect 41 of 110 light edits, 80 of 109 rewrites and 93 of 108 drafts. Recht detects 36, 63 and 85. At 32 false alarms among 3,294 financial answers the experts catch 2,836 generated answers, the continuation 2,735 and Recht 1,837.

### EditLens

Pass `--editlens` or use `score(text, editlens=True)` for the external document protocol. It scores the bag of words once over the document. The standalone networks return their original sigmoid scores. The regressions retain their probability calibration. Each flag uses Wizard Boxer’s 0.1% target, with the released cutoff for Recht and the 99.9th percentile of 19,477 human development scores floored at 0.5 for the other models.

[EditLens](https://huggingface.co/datasets/pangram/editlens_iclr) assigns separate labels to human, fully generated and AI-edited passages. F1 compares only the first two. Each cell gives **fixed F1 / number of generated passages detected at four human flags**. For the second statistic, count generated scores strictly above the fifth-highest human score within each split.

| Model | Main (2,021 generated) | Enron (1,847) | Llama (2,012) |
|:--|--:|--:|--:|
| Recht v3 | 99.10% / 2,001 | 90.42% / 1,641 | 96.64% / 1,935 |
| Pooled logit | 99.15% / 2,000 | 83.54% / 1,643 | 98.05% / 1,975 |
| Genre experts | 99.23% / 2,002 | 88.84% / 1,648 | 97.79% / 1,963 |
| Continued v3 | 98.93% / 1,982 | 78.92% / 1,553 | 99.10% / 1,983 |

At the preset external cutoff, the experts recover five of Recht’s misses on Main without losing any of his detections. Both flag three human passages. The continuation improves Llama detection but loses 88 Enron detections at the same four-flag budget. On the separate human holdouts, the experts flag 73 of 105,322 documents and 10 of 15,000 emails. [Full comparison and PDF stress test](../large/README.md#wizard-boxers-default-cutoff).

## Estimation

- **Inputs.** The v3 word classifier uses overlapping 300-word windows with stride 250 for passages over 380 words. We use the second-highest score or the sole score for a single window. The neural classifier reads a digit-masked, whitespace-normalized prefix of 512 tokens. Clip both log odds to ±16.1181 and divide by ten. Append the normalized mean of the 768-coordinate token vectors from a separate pretrained network reading up to 8,192 unmasked tokens. Add an intercept.
- **Pooled logit.** Minimize total logistic loss on 20,439 texts plus the sum of squared slopes divided by 200.
- **Genre experts.** Fit a common regression and five centered deviations jointly on the 19,864 rows marked `expert`. Each genre gets equal total weight. Use the same objective with divisor 20. Only the common intercept is unpenalized. A word and bigram classifier estimates the most likely genre and its probability q. The winning deviation gets weight `clip((q − .50)/.35, 0, 1)`, set to zero below the genre’s fifth percentile of leave-one-out cosine similarity.
- **Continuation.** Initialize all 22 layers and the classification head from Recht’s released v0.3.1 checkpoint. Of 9,731 local pairs, 8,686 meet the 0.55 edit criterion. Use binary labels, PDF augmentation probability 0.35 on both classes, 512 tokens, shuffle and augmentation seed 1337, and training seed 42. Run AdamW on the first 4,096 shuffled passages in batches of 16, with gradient norm capped at one and weight decay 0.01. Warm up for 16 updates to a learning rate of 0.000003 and then use cosine decay. Mean AUC on 3,202 development passages selects step 256 among steps 64, 128 and 256.
- **Calibration.** Fit an intercept and slope on 3,430 separate passages, balancing genres and the two labels within genre. The preset cutoff is the genre-weighted 99th percentile on a further 5,935 human passages. The stored regression coefficients include this calibration.

The continued checkpoint modifies all encoder layers and the binary classification head of Wizard Boxer v3, derived from Answer.AI and LightOn’s ModernBERT-base. See [NOTICE](../NOTICE) and the [Apache 2.0 license](../large/Apache-2.0). The [source register](../large/README.md#source-register) identifies the examples that require separate access.
