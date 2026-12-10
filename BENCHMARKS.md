# Released detectors and the two packaged Large regressions

At a score cutoff of 0.5, Recht’s v2 ModernBERT led these six models on all three EditLens tests. The Large genre experts reached 92.50% F1 on the main test, compared with 87.58% for pooled logit and 99.63% for v2. The Large models detected more AI edits, but also flagged more human prose. On the main test the experts flagged 229 of 2,010 human passages and pooled logit flagged 405. Each of Recht’s neural models flagged four.

| Detector | Holdout FP | Email FP | Main AUC | Main F1 | Enron F1 | Llama F1 | Edit recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recht v2 BoW | 355 | 5 | 0.99810 | 96.50% | 61.37% | 72.05% | 31.19% |
| Recht v2 ModernBERT | 68 | 37 | 0.99981 | 99.63% | 95.41% | 99.50% | 43.53% |
| Recht v3 BoW | 341 | 3 | 0.99811 | 96.71% | 58.18% | 73.41% | 30.90% |
| Recht v3 ModernBERT | 116 | 18 | 0.99968 | 99.30% | 92.78% | 97.56% | 47.66% |
| Large pooled logit | 15,467 | 797 | 0.94621 | 87.58% | 65.93% | 90.68% | 76.72% |
| Large genre experts | 10,516 | 572 | 0.97516 | 92.50% | 62.70% | 94.54% | 69.06% |

Holdout FP and Email FP count false positives among 105,322 human documents from 12 domains and 15,000 human Enron emails, respectively. [EditLens](https://huggingface.co/datasets/pangram/editlens_iclr) supplies three separate tests. AUC and F1 compare human writing with fully generated text. Edit recall is the share of 2,010 AI-edited passages flagged on the main test.

At the default 0.1% false-positive target, the packaged Large experts scored 29.45% F1 and pooled logit scored 20.20%. The gap persists at equal false positives. At 0.5, Recht’s v3 neural model detected 1,997 generated passages with four false alarms. Lowering its cutoff to just above the fifth-highest human score adds four detections. The opening table uses this same rule for every detector.

<details>
<summary>Results at the default and strict cutoffs</summary>

We use the cutoffs released with Recht’s detectors. For each Large regression we apply his calibration rule to 19,477 human development documents. The default and strict cutoffs are the 99.9th and 99.99th percentiles of those scores, each with a floor of 0.5. We keep both cutoffs fixed across tests.

| Detector | Holdout FP | Email FP | Main F1 | Strict holdout FP | Strict email FP | Strict main F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recht v2 BoW | 141 | 2 | 94.91% | 23 | 0 | 88.00% |
| Recht v2 ModernBERT | 68 | 37 | 99.63% | 11 | 0 | 95.99% |
| Recht v3 BoW | 142 | 1 | 95.02% | 17 | 0 | 85.24% |
| Recht v3 ModernBERT | 74 | 16 | 99.10% | 10 | 2 | 97.70% |
| Large pooled logit | 90 | 0 | 20.20% | 4 | 0 | 3.31% |
| Large genre experts | 62 | 0 | 29.45% | 7 | 0 | 9.79% |

</details>

Recht’s rows come from his [v2 and v3 results](https://github.com/benjamin-recht/wizard-boxer/tree/de0740278af6c3164dd5729ab4ba79f2eb398e43/results). We evaluated both Large models with the v3 document protocol. [Reproduction instructions](large/README.md#reproduce-the-wizard-boxer-comparison).
