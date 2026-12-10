# Two regressions on ModernBERT-large

[Paper](https://lalten.org/quomodoc/docs/supervised-learning-for-ai-prose-detection) · [Try the detectors](https://lalten.org/prose/)

For the general-purpose detector, see the [Base models](../base/README.md).

Both Large models use one pass through the same fine-tuned encoder. On 18,904 test passages, weighting eight domains equally, the genre experts had the highest recall under a common 1% false-positive cap.

| Detector | Mean AUC | Recall at cap | Recall at preset cutoff | FPR at preset cutoff |
|---|---:|---:|---:|---:|
| Large alone | .918 | 38.4% | 54.9% | 2.19% |
| Large pooled logit | .915 | 55.6% | 55.7% | 1.02% |
| Large genre experts | .922 | 58.3% | 61.5% | 1.48% |

## Score a passage

Run from the repository root.

```sh
uv sync --extra neural
uv run --extra neural python -m large < passage.txt
```

The command returns both calibrated probabilities, preset cutoffs and flags. It defaults to CPU. Use `--device cuda` for CUDA. For repeated calls, import `Detector` from `large`, construct `score = Detector()` once and call `score(text)`. The first run downloads the [753 MiB encoder](https://github.com/apoorvalal/wizard-boxer/releases/tag/large-v1) and Recht’s v2 word model into the Wizard Boxer cache. Both files are verified by SHA-256 before loading. No text goes to an inference service.

The encoder reads up to 512 tokens with numbers masked. Its mean vector gives both a scalar score and a unit embedding with 1,024 coordinates. The lexical predictor takes the second-highest word logit across Wizard Boxer windows, or the sole logit for a single window. Clip each logit to ±16.1181 and divide by ten. Append the embedding to obtain 1,026 predictors.

The pooled regression has one set of slopes. The second regression adds a centered adjustment for the most likely genre, shrinking its weight to zero for uncertain or unfamiliar prose. The gate reads word and adjacent-word counts alone. Both heads incorporate the fitted calibration. Adding spaces before punctuation reduced the experts’ detections from 428 to zero in a 745-passage formatting test.

The encoder file stores the encoder matrices in float16 and the other weights in float32. Inference uses float32 arithmetic. Rounding the matrices preserved all decisions for both heads on the benchmark. The 1.7 MB numeric archive contains the two regressions, gate and cutoffs. No optimizer, second encoder or training environment is needed.

## Reproduce the Wizard Boxer comparison

This branch includes [Recht’s v3 evaluation code](https://github.com/benjamin-recht/wizard-boxer/tree/de0740278af6c3164dd5729ab4ba79f2eb398e43). Use a Hugging Face account with access to [Pangram EditLens](https://huggingface.co/datasets/pangram/editlens_iclr). From the root of this fork, with the neural dependencies installed, run

```sh
uv run --extra neural python 01_build_pool.py --out-dir data/ben \
  --manifest data/ben/manifest.json --samples data/ben/samples.json
uv run --extra neural python -m large.benchmark data/ben > data/ben/large.json
```

The benchmark uses CUDA with FP16 autocasting. It follows the v3 document scorer, masking digits and collapsing whitespace, with a single lexical score for the whole document and the first 512 tokens for the encoder. The passage command above uses sliding lexical windows. The two regressions and the genre gate stay fixed. Each regression gets its own cutoffs from the 19,477 human development documents using the upstream quantile rule. The upstream evaluation functions count false positives and score all three EditLens splits. EditLens contributes no training or calibration examples.

## Samples and training

```sh
python large/sources.py
mkdir -p data
python large/sources.py --pairs data/open-pairs.jsonl
python large/sources.py --hc3 data/hc3.jsonl --pairs data/with-hc3.jsonl
```

[The compressed JSONL](sources.jsonl.gz) indexes 51,910 passages by document family, source, split, label and text digest. The five splits are training (20,439), development (3,202), probability calibration (3,430), human cutoff calibration (5,935) and test (18,904). The test field `sample` identifies the eight evaluation domains. A family stays in one split. A test edit and its human control can come from different families. In training, `expert` identifies the 19,864 rows used for the genre regression. The pooled logit uses every training row.

The file includes 11,530 passages. The exporter yields 2,629 complete training pairs directly and 9,095 with the pinned English HC3 file. Supply additional locally authorized JSONL files with a `text` field using repeatable `--extra` arguments. Exact SHA-256 matches restore missing text. With all local inputs the loader reproduces the 9,731 pairs in training order, including repeated originals and soft targets. The mirrors embed their human counterparts. Pass an empty human file and the exported mirrors to the [upstream paired reader](../data_utils.py) with digit masking and soft labels enabled.

We updated all 28 layers on 6,466 Q&A, 2,309 scientific, 596 complaint, 266 product and 94 agency pairs. Training used two shuffled epochs, 16 passages per update, AdamW with peak learning rate 0.00003, decay 0.01 and cosine annealing. Originals target zero. Fresh drafts and answers target one. Edits target one minus the share of generated word trigrams in the original, clipped to [0.35, 0.95]. Edits above 0.78 overlap or below the length floor of 45% were omitted from the neural fit. Only accepted machine rows carry a `target`. The logistic fits used binary labels and ridge penalties with inverse strength 100 for pooled and 10 for experts. We weighted the latter sample equally by genre.

## The v3 comparison

The original Large genre experts had the highest mean recall at a 1% false-positive cap on our eight-domain test. On EditLens, the strongest regressions kept Recht’s neural score and a separate, frozen ModernBERT-base embedding.

### What changed in training

Recht kept the 22-layer ModernBERT-base architecture. For [v3](https://github.com/benjamin-recht/wizard-boxer/tree/de0740278af6c3164dd5729ab4ba79f2eb398e43) he added scholarly drafts, filtered out light edits, switched from fractional to binary labels, cleaned up PDF extraction artifacts and added simulated citations, equations, table references and broken hyphens to **both** classes. His v3 neural fit used 69,265 pairs after one round of hard-negative mining. V2 used 69,256 after two rounds.

We started both Large fits from the same pretrained checkpoint. Applying the v3 minimum edit score of 0.55 to our 9,731 pairs left 8,686. The [upstream reader](../data_utils.py) and [training code](../04_train_neural.py) reproduce the inputs with `--mask-digits --collapse-whitespace --min-soft-label 0.55 --pdf-aug 0.35` and binary labels. Both fits updated all 28 layers for two epochs with 512 tokens, 16 passages per update and AdamW at a peak learning rate of 0.00003. Our implementation packs sequences and uses BF16 on CUDA. We retained our own training pairs because Recht’s generated corpus is unavailable. We did no new mining.

**Base** regressions use the indicated Wizard Boxer word and neural scores and 768 coordinates from a separate frozen encoder. **Large** regressions use the corresponding word model, the scalar score from our own Large fit and its 1,024 mean-pooled coordinates. We refit the pooled and genre regressions on the same respective training rows, retaining their penalties, text-based genre classifier and calibration splits. The packaged Large models use the v2 recipe. The v3 fits below are experimental.

### Which inputs explain the EditLens gap?

We held the v3 word score fixed and varied the other two inputs independently. We report EditLens main F1 at each model’s development cutoff for a 0.1% false-positive target. The next column counts true positives (TP) among 2,021 generated passages at a maximum of four false positives (FP) among 2,010 human passages. The final column reports mean recall on our eight-domain test under a common 1% false-positive cap.

| Neural score | Embedding | Pooled F1 | Experts F1 | Experts TP at 4 FP | Experts recall at 1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Recht v3 | Frozen Base | 99.15% | 99.23% | 2,002 | 44.8% |
| Recht v3 | Tuned Large | 22.99% | 44.80% | 715 | 48.2% |
| Tuned Large | Frozen Base | 11.81% | 29.84% | 428 | 42.5% |
| Tuned Large | Tuned Large | 8.06% | 38.56% | 535 | 46.8% |

Replacing either neural input with one from our Large fit reduced EditLens F1. Even with the same allowance of four false positives, the best of the three regressions with a Large input found only 715 generated passages. The regression with both original inputs found 2,002.

### The eight-domain test

We average each metric across scientific writing, consumer complaints, contracts, product recalls, Federal Register summaries, speeches, general Q&A and finance Q&A. The 18,904 passages include model edits as positives. **Recall at cap** uses the highest recall attainable with one threshold per model and a mean test false-positive rate at or below 1%. **Preset** uses the cutoff selected on 5,935 separate human passages after probability calibration on 3,430 passages.

| Detector | Mean AUC | Recall at cap | Recall at preset | FPR at preset |
| :--- | ---: | ---: | ---: | ---: |
| Recht v2 BoW | 0.774 | 14.1% | 14.5% | 1.13% |
| Recht v3 BoW | 0.767 | 13.2% | 14.8% | 1.23% |
| Recht v2 ModernBERT | 0.895 | 33.3% | 35.9% | 1.23% |
| Recht v3 ModernBERT | 0.889 | 29.1% | 32.5% | 1.39% |
| Base pooled, v2 scores | 0.887 | 45.6% | 51.8% | 2.24% |
| Base pooled, v3 scores | 0.882 | 41.3% | 54.9% | 2.91% |
| Base experts, v2 scores | 0.905 | 49.2% | 52.6% | 1.50% |
| Base experts, v3 scores | 0.902 | 44.8% | 57.3% | 2.27% |
| TF-IDF logit | 0.813 | 21.4% | 30.2% | 2.58% |
| Continued ModernBERT-base | 0.912 | 36.0% | 42.7% | 2.09% |
| Qwen3.5-9B LoRA | 0.899 | 27.3% | 52.5% | 4.54% |
| Tuned DistilRoBERTa | 0.852 | 6.6% | 46.8% | 8.20% |
| Large, v2 recipe | 0.918 | 38.4% | 54.9% | 2.19% |
| Large, v3 recipe | 0.915 | 52.0% | 58.1% | 1.85% |
| Large pooled, v2 recipe | 0.915 | 55.6% | 55.7% | 1.02% |
| Large pooled, v3 recipe | 0.903 | 51.0% | 55.6% | 1.65% |
| Large experts, v2 recipe | 0.922 | 58.3% | 61.5% | 1.48% |
| Large experts, v3 recipe | 0.915 | 46.8% | 53.8% | 1.73% |

The v3 recipe raised standalone Large recall at the cap from 38.4% to 52.0%. Large pooled recall fell from 55.6% to 51.0% and Large expert recall fell from 58.3% to 46.8%. Refitting with the old word score and the new Large encoder gave 47.1% recall, close to the 46.8% with both v3 inputs. The largest declines were in product recalls and scientific writing.

### Wizard Boxer’s default cutoff

We use the released thresholds for Recht’s models. For each regression and Large encoder we set the cutoff to the 99.9th percentile among 19,477 human development scores, with a floor of 0.5. Our rerun flagged 75 human holdout documents with Recht’s v3 model at the default cutoff. His published count is 74. Holdout and email columns count false alarms among 105,322 documents and 15,000 Enron emails. EditLens F1 compares human and fully generated passages, excluding edits. The last two columns count detections and false alarms on the same 79 machine-written scientific drafts and 841 human passages of at least 100 words from our test. We ran [Recht’s PDF stress test](../09_stress_test_pdf.py) on both classes. It adds citations, table references, equation fragments, footnotes and split words, then wraps the text every 12 words.

| Detector | Holdout FP | Email FP | Main F1 | Enron F1 | Llama F1 | Clean TP / FP | PDF TP / FP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recht v2 ModernBERT | 68 | 37 | 99.63% | 95.41% | 99.50% | 44 / 1 | 1 / 0 |
| Recht v3 ModernBERT | 75 | 16 | 99.10% | 90.42% | 96.64% | 47 / 1 | 45 / 1 |
| Base pooled, v2 scores | 127 | 55 | 99.55% | 71.38% | 99.65% | 22 / 0 | 0 / 0 |
| Base pooled, v3 scores | 64 | 9 | 99.15% | 83.54% | 98.05% | 45 / 1 | 38 / 1 |
| Base experts, v2 scores | 147 | 17 | 99.70% | 84.89% | 99.53% | 30 / 0 | 0 / 0 |
| Base experts, v3 scores | 73 | 10 | 99.23% | 88.84% | 97.79% | 46 / 1 | 42 / 1 |
| Large, v2 recipe | 97 | 0 | 0.69% | 0.32% | 30.28% | 0 / 0 | 0 / 0 |
| Large, v3 recipe | 90 | 0 | 2.92% | 0.43% | 49.50% | 0 / 0 | 0 / 0 |
| Large pooled, v2 recipe | 90 | 0 | 20.20% | 1.61% | 56.13% | 47 / 0 | 0 / 0 |
| Large pooled, v3 recipe | 102 | 1 | 8.06% | 1.93% | 55.30% | 16 / 0 | 2 / 0 |
| Large experts, v2 recipe | 62 | 0 | 29.45% | 3.20% | 67.72% | 8 / 0 | 0 / 0 |
| Large experts, v3 recipe | 102 | 0 | 38.56% | 9.00% | 66.51% | 0 / 0 | 0 / 0 |

The Base experts with v2 scores had higher main F1 than those with v3 scores (99.70% versus 99.23%) and twice as many false alarms on the human holdout (147 versus 73). At a common allowance of four human flags on EditLens main, the v2 experts detected 1,996 generated passages and the v3 experts detected 2,002.

The clearest gain from v3 came on PDF text. At the default cutoff, the Base experts went from detecting none of the 79 formatted drafts to detecting 42, with one human flag. At a cutoff of 0.5, Recht’s own v2 detector fell from 44 detections on clean text to one after formatting. V3 detected 49 in both conditions.

<details>
<summary>EditLens and PDF results at 0.5</summary>

F1 and edit recall use a 0.5 cutoff. Edit recall is the share of 2,010 AI-edited main-test passages flagged at 0.5.

| Detector | Main AUC | Main F1 | Enron F1 | Llama F1 | Edit recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Recht v2 ModernBERT | 0.99981 | 99.63% | 95.41% | 99.50% | 43.53% |
| Recht v3 ModernBERT | 0.99968 | 99.30% | 92.78% | 97.56% | 47.66% |
| Base pooled, v2 scores | 0.99982 | 87.39% | 98.00% | 87.32% | 90.70% |
| Base pooled, v3 scores | 0.99981 | 86.76% | 94.57% | 86.68% | 88.66% |
| Base experts, v2 scores | 0.99980 | 94.57% | 98.85% | 94.55% | 84.92% |
| Base experts, v3 scores | 0.99976 | 94.13% | 95.94% | 94.13% | 78.86% |
| Large, v2 recipe | 0.91127 | 78.75% | 33.04% | 94.89% | 50.70% |
| Large, v3 recipe | 0.94000 | 74.62% | 59.67% | 96.90% | 38.66% |
| Large pooled, v2 recipe | 0.94621 | 87.58% | 65.93% | 90.68% | 76.72% |
| Large pooled, v3 recipe | 0.93962 | 88.93% | 71.21% | 92.03% | 72.19% |
| Large experts, v2 recipe | 0.97516 | 92.50% | 62.70% | 94.54% | 69.06% |
| Large experts, v3 recipe | 0.97146 | 93.70% | 75.54% | 95.83% | 61.99% |

| Detector | Clean TP | PDF TP | Clean FP | PDF FP |
| :--- | ---: | ---: | ---: | ---: |
| Recht v2 ModernBERT | 44 | 1 | 1 | 0 |
| Recht v3 ModernBERT | 49 | 49 | 1 | 1 |
| Base pooled, v2 scores | 77 | 48 | 80 | 10 |
| Base pooled, v3 scores | 75 | 67 | 70 | 23 |
| Base experts, v2 scores | 76 | 55 | 75 | 14 |
| Base experts, v3 scores | 75 | 74 | 55 | 54 |
| Large, v2 recipe | 75 | 58 | 16 | 1 |
| Large, v3 recipe | 76 | 72 | 31 | 18 |
| Large pooled, v2 recipe | 79 | 76 | 85 | 29 |
| Large pooled, v3 recipe | 77 | 77 | 79 | 87 |
| Large experts, v2 recipe | 78 | 77 | 86 | 31 |
| Large experts, v3 recipe | 77 | 77 | 81 | 75 |

</details>

## Source register

- [HC3 English](https://huggingface.co/datasets/Hello-SimpleAI/HC3/blob/4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl) supplies human and ChatGPT answers. Use the [pinned download](../README.md#optional-hc3-experiment-with-frozen-embeddings) under its research terms. Finance stays out of training.
- [arXiv body text](https://huggingface.co/datasets/ragarwal/arxiv-markdown/tree/64afbfa92b18789ab91e5f6cb84543202187d49a) and [abstracts and metadata](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/tree/c428226b689a0e17db2cd55265133b9eca15d97f) use versions from before 2023. The first record per paper includes the author list, title, version URL and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) or [CC0](https://creativecommons.org/publicdomain/zero/1.0/) link in `credit`. The passages are extracts with normalized formatting and restored equations. Machine variants are adaptations. The 41 earlier pilot pairs are indexed only.
- [CPSC](https://www.cpsc.gov/Recalls/CPSC-Recalls-Application-Program-Interface-API-Information) supplies federal recall descriptions. [Federal Register](https://www.federalregister.gov/developers/documentation/api/v1) supplies agency summaries from 2018–21. [State of the Union](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/state_union.zip) supplies test speeches.
- [Archived CFPB complaints](https://web.archive.org/web/20260815141332/https://files.consumerfinance.gov/ccdb/complaints.csv.zip) contributed masked, pre-November 2022 narratives. The [Atticus Project’s CUAD v1](https://www.atticusprojectai.org/cuad/) supplied test clauses. These sources use hashed family IDs and omit the texts and edits.
- Human originals have `ai=0`. For `ai=1`, the writer codes identify ChatGPT (hc3), GPT-6.2 Sol, GPT-6.3 Astra, Claude Opus and Sonnet, Gemini 4 Neon, or local Qwen2.5-3B. Tasks distinguish answers, light edits, substantive rewrites and new drafts. Drafts use topic notes. Edits and rewrites use the source text, preserving marked equations.

The encoder and tokenizer derive from [ModernBERT-large by Answer.AI and LightOn](https://huggingface.co/answerdotai/ModernBERT-large/tree/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) under [Apache 2.0](Apache-2.0). We replaced the language-model head, fine-tuned the encoder and exported the weights for inference. The data retain the source-specific terms above.
