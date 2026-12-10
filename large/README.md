# Two regressions on ModernBERT-large

[Paper](https://lalten.org/quomodoc/docs/supervised-learning-for-ai-prose-detection) · [Try the detectors](https://lalten.org/prose/)

Both models use one pass through the same fine-tuned encoder. On 18,904 test passages, weighting eight domains equally, the genre experts had the highest recall under a common 1% false-positive cap.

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

## Source register

- [HC3 English](https://huggingface.co/datasets/Hello-SimpleAI/HC3/blob/4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl) supplies human and ChatGPT answers. Use the [pinned download](../README.md#optional-hc3-experiment-with-frozen-embeddings) under its research terms. Finance stays out of training.
- [arXiv body text](https://huggingface.co/datasets/ragarwal/arxiv-markdown/tree/64afbfa92b18789ab91e5f6cb84543202187d49a) and [abstracts and metadata](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/tree/c428226b689a0e17db2cd55265133b9eca15d97f) use versions from before 2023. The first record per paper includes the author list, title, version URL and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) or [CC0](https://creativecommons.org/publicdomain/zero/1.0/) link in `credit`. The passages are extracts with normalized formatting and restored equations. Machine variants are adaptations. The 41 earlier pilot pairs are indexed only.
- [CPSC](https://www.cpsc.gov/Recalls/CPSC-Recalls-Application-Program-Interface-API-Information) supplies federal recall descriptions. [Federal Register](https://www.federalregister.gov/developers/documentation/api/v1) supplies agency summaries from 2018–21. [State of the Union](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/state_union.zip) supplies test speeches.
- [Archived CFPB complaints](https://web.archive.org/web/20260815141332/https://files.consumerfinance.gov/ccdb/complaints.csv.zip) contributed masked, pre-November 2022 narratives. The [Atticus Project’s CUAD v1](https://www.atticusprojectai.org/cuad/) supplied test clauses. These sources use hashed family IDs and omit the texts and edits.
- Human originals have `ai=0`. For `ai=1`, the writer codes identify ChatGPT (hc3), GPT-6.2 Sol, GPT-6.3 Astra, Claude Opus and Sonnet, Gemini 4 Neon, or local Qwen2.5-3B. Tasks distinguish answers, light edits, substantive rewrites and new drafts. Drafts use topic notes. Edits and rewrites use the source text, preserving marked equations.

The encoder and tokenizer derive from [ModernBERT-large by Answer.AI and LightOn](https://huggingface.co/answerdotai/ModernBERT-large/tree/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) under [Apache 2.0](Apache-2.0). We replaced the language-model head, fine-tuned the encoder and exported the weights for inference. The data retain the source-specific terms above.
