# WizardBoxing

**Entry · Base genre experts for AI prose detection**

[Try it on Lalten](https://lalten.org/prose/) · [Read the paper](https://lalten.org/quomodoc/docs/supervised-learning-for-ai-prose-detection) · [Model and data](https://github.com/apoorvalal/wizard-boxer/blob/main/base/README.md)

Given a passage, the entry estimates the probability that a language model wrote or edited it. It uses the passage alone. On 18,904 passages from eight domains, the detector ranks an AI passage above a human one from the same domain **90.2%** of the time. On EditLens main it detects **2,002 of 2,021** fully generated passages at four false alarms.

## Run the entry

From the repository root or the extracted archive, use Python 3.12. The following installs the CPU build on Linux.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python submission.py --jsonl < examples/passages.jsonl
```

The first run from a checkout downloads three public checkpoints and verifies their SHA-256 digests. The offline archive includes all three. For a single passage, pipe UTF-8 text to `python submission.py`. For repeated calls in Python, import `predict` from `submission` and call `predict(text)` to obtain a float. The model loads once per process.

**Batch format.** `--jsonl` reads one object per line with a string or integer `id` and a nonempty `text`. The scorer preserves order and repeated IDs, ignores other fields and stops on malformed input with a line number. It accepts up to 8,192 tokens per passage. The first example returns approximately

```json
{"id":"train-01","probability":0.942720,"cutoff":0.897639,"flagged":true}
```

Use `probability` for ranking. The flag compares the unrounded probability with a cutoff estimated on 5,935 human passages. The probability scale comes from 3,430 separate passages, balancing human and AI examples within five equally weighted genres. At this **preset cutoff**, recall averaged 57.3% and the false-positive rate averaged 2.27% across the eight test domains.

## Why this model

[Ben Recht’s Wizard Boxer v3](https://github.com/benjamin-recht/wizard-boxer/tree/de0740278af6c3164dd5729ab4ba79f2eb398e43) supplies two scores, one from word and character counts and another from a fine-tuned ModernBERT-base network. A separate frozen ModernBERT-base supplies 768 features. A logistic regression combines these inputs and adjusts its coefficients according to the genre inferred from the passage. When none of the five training genres fits the language well, the adjustment falls to zero.

The Large experts lead on the eight domains we assembled. On independent reviews, news and creative writing, the Base experts catch 1,380 more generated passages at the same false-alarm count. We chose Base for transfer across sources.

| Detector | Mean AUC | Recall at cap | EditLens main F1 | Detected at four flags |
|:--|--:|--:|--:|--:|
| Recht v3 neural | .889 | 29.1% | 99.10% | 2,001 |
| Base pooled logit | .882 | 41.3% | 99.15% | 2,000 |
| **Base genre experts** | **.902** | **44.8%** | **99.23%** | **2,002** |
| Continued v3 | .897 | 43.2% | 98.93% | 1,982 |
| Large pooled logit | .915 | 55.6% | 20.20% | 582 |
| Large genre experts | .922 | 58.3% | 29.45% | 622 |

The first two columns average eight domains equally and count machine edits as positives. Recall uses one cutoff per detector at a mean false-positive rate of at most 1%. [EditLens](https://huggingface.co/datasets/pangram/editlens_iclr) compares fully generated text with human originals. Its F1 column uses Wizard Boxer’s 0.1% development target. The last column allows four false alarms among 2,010 human originals. These are benchmark comparisons. The entry always uses the preset passage rule above.

## Verify and package

```sh
python -m unittest test_submission
```

To build the offline entry from a checkout, run `python bundle.py`. Extract `dist/WizardBoxing.zip` in a new directory and run `sha256sum -c SHA256SUMS` there. Once the Python dependencies are installed, the extracted scorer reads its local `weights/` directory without a network connection. To require an alternate local directory, pass `--weights PATH`.

## Research materials

- [Base models and training details](https://github.com/apoorvalal/wizard-boxer/tree/main/base) cover the pooled logit, genre experts, and the single-network continuation of Recht v3.
- [Matched data and source register](https://github.com/apoorvalal/wizard-boxer/blob/main/large/README.md#samples-and-training) document the five training sources, held-out document families and separately licensed texts.
- [Benchmarks](https://github.com/apoorvalal/wizard-boxer/blob/main/BENCHMARKS.md) and [Large comparisons](https://github.com/apoorvalal/wizard-boxer/blob/main/large/README.md#the-v3-comparison) give the holdout counts, PDF stress tests and fixed-cutoff results.
- [Recht’s original tutorial](https://github.com/apoorvalal/wizard-boxer/blob/main/UPSTREAM.md) documents the upstream pipeline and pretrained detectors.

Code and bag-of-words weights use the [MIT license](LICENSE). ModernBERT weights use [Apache 2.0](large/Apache-2.0). See [NOTICE](NOTICE) for attribution.
