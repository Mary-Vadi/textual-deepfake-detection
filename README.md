# TextSleuth

[![tests](https://github.com/Mary-Vadi/textual-deepfake-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Mary-Vadi/textual-deepfake-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green) 
 
A detector for AI-generated text built as a small team of agents. Three analysts each look at the text from a different angle (how predictable it is to a language model, how it is written, and what it says), and a meta-agent decides how much to trust each of them for this particular text before giving a verdict. When the analysts disagree, the meta-agent checks the text window by window to see whether only part of it was generated. 

It runs as a Python library, a command-line tool and a small web app with an API.

I built this after my MSc research on AI-text detection under domain shift. Single detectors are brittle: a statistical score works well on long news articles and falls apart on short or unusual text, while style features have the opposite problem. Letting each method report how reliable it is, and combining them with that in mind, is a simple way to get something that fails more gracefully.

<!-- RESULTS -->

## How it works

```mermaid
flowchart LR
    T[Text] --> P[Meta-agent: profile and plan]
    P --> S1[Statistical agent<br/>GPT-2 token statistics]
    P --> S2[Stylometric agent<br/>18 style features]
    P --> S3[Semantic agent<br/>sentence embeddings]
    S1 --> C[Combine, weighted by<br/>learned trust x reliability]
    S2 --> C
    S3 --> C
    C --> D{Disagreement or<br/>close call?}
    D -- yes --> W[Scan 4-sentence windows]
    D -- no --> V[Verdict + explanation]
    W --> V
```

Each analyst returns the same kind of finding: a calibrated probability that the text is AI-generated, a reliability between 0 and 1, and a few sentences of evidence in plain English.

The statistical agent runs the text through GPT-2 and summarises the token-level numbers: average log-probability, log-rank, entropy, how often the actual token was the model's first choice, and the Fast-DetectGPT curvature (Bao et al., 2024), computed analytically from the same forward pass. It skips texts under 40 words and trusts itself less on short or non-English text.

The stylometric agent needs no model at all. It measures sentence-length variation, vocabulary richness (MATTR), function words, contractions, first-person use, formal connectives such as "moreover", punctuation variety, repeated trigrams, sentence openers, readability and list formatting.

The semantic agent embeds each sentence with `all-MiniLM-L6-v2`. The averaged document vector goes into a linear classifier along with three flow features: how similar neighbouring sentences are, how much that varies, and how far the topic drifts between the two halves.

Every analyst also checks whether the text looks like its training data. If its features are far outside what it saw in training, it keeps its score but lowers its reliability and says so in the evidence.

The meta-agent combines the analysts on the logit scale. Each one's weight is a learned trust value (non-negative, fitted on a separate split from the analysts themselves) multiplied by its reliability for this text, so a skipped or unreliable analyst simply counts for less. Two thresholds are chosen on held-out data: a text is flagged as AI only if about 5% or fewer of human validation texts would score that high, and cleared as human only if about 5% or fewer of AI texts would score that low. Anything in between is reported as uncertain. When the score is in or near that grey zone, or the analysts disagree, it scores overlapping 4-sentence windows on their own and reports a mixed verdict if it finds both human-looking and AI-looking passages.

Every step goes into a trace, so you can see exactly why it decided what it did:

```
Profiled the text: 193 words, 16 sentences, 2 paragraphs.
Plan: run stylometric, statistical, semantic.
stylometric agent: P(AI) = 0.28, reliability 1.00.
statistical agent: P(AI) = 0.79, reliability 0.98.
semantic agent: P(AI) = 0.85, reliability 1.00.
Combined score P(AI) = 0.76 ...; disagreement 0.26.
Escalating because the analysts disagree: scoring 4-sentence windows.
Scanned 7 windows: 4 look AI-written, 3 look human-written.
Both kinds of window are present, so the verdict is mixed.
```

## Getting started

```bash
git clone https://github.com/Mary-Vadi/textual-deepfake-detection.git
cd textual-deepfake-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

The detector needs fitted models in `models/`. Train them once with `textsleuth train` (see [Training your own](#training-your-own)) or with the Colab notebook. GPT-2 and the embedding model download from Hugging Face on first use.

```bash
textsleuth analyse essay.txt            # readable report
textsleuth analyse essay.txt --trace    # plus the meta-agent's steps
textsleuth analyse essay.txt --json     # full report as JSON
cat essay.txt | textsleuth analyse -
```

Web app and API:

```bash
textsleuth serve        # http://127.0.0.1:8000
```

```bash
curl -X POST http://127.0.0.1:8000/analyse \
     -H "Content-Type: application/json" \
     -d '{"text": "Paste a paragraph here..."}'
```

From Python:

```python
from textsleuth.meta import MetaAgent

detector = MetaAgent.load("models")
report = detector.analyse(open("essay.txt").read())
print(report.verdict, report.probability)
for f in report.findings:
    print(f.agent, f.probability, f.evidence)
```

With Docker:

```bash
docker build -t textsleuth .   # after training, so models/ is filled
docker run -p 8000:8000 textsleuth
```

## Training your own

```bash
textsleuth train --config configs/mage_small.yaml
```

This downloads [MAGE](https://huggingface.co/datasets/yaful/MAGE) (Li et al., 2024), takes a balanced sample across its ten domains, extracts features once (they are cached in `data/cache`), fits the three analysts on the training split, fits the meta-agent on half of the validation split and picks the thresholds on the other half. It then evaluates on the MAGE test set and on MAGE's two unseen sets, which come from new domains and GPT-4, one of them paraphrased. Results go to `results/`.

To train on your own data, point `dataset` in the config at a CSV or JSONL file with a `text` column and a `label` column (1 = AI, 0 = human). A `domain` column is optional and gives you a per-domain breakdown.

There is a Colab notebook in `notebooks/` if you want a free GPU, and `configs/mage_large.yaml` swaps in a bigger scorer and embedder.

## Optional: an LLM to write the explanation

By default the explanation is built from a template. If you point it at any OpenAI-compatible endpoint (OpenAI, a local Ollama or vLLM server, the Hugging Face router), an LLM writes it instead. The LLM only receives the structured findings, never the text itself, and is told not to add evidence of its own. If the call fails, the template is used.

```bash
export TEXTSLEUTH_NARRATOR_URL=http://localhost:11434/v1
export TEXTSLEUTH_NARRATOR_MODEL=llama3.1:8b
```

## Project layout

```
src/textsleuth/
  agents/            the three analysts and their shared base class
  meta.py            meta-agent: planning, combining, escalation, explanation
  combiner.py        learned trust weights and thresholds
  calibration.py     standardised logistic models, saved as plain JSON
  training.py        data loading, feature caching, fitting and evaluation
  api.py, static/    FastAPI service and the web page
  narrator.py        optional LLM explanations
  cli.py
tests/               pytest suite with fake backends, no downloads needed
configs/             training configs
models/              fitted models used by default
results/             metrics from the last training run
```

Fitted models are stored as JSON arrays rather than pickles, so loading a model never executes code, and inference only needs numpy plus the two Hugging Face models.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use a fake language model and a fake embedder over a synthetic corpus, so they run in a few seconds on CPU and in CI. One extra test checks the real GPT-2 code path against a numpy reference when `torch` and `transformers` are installed.

## Limitations

A detector score is evidence, not proof, and should never be the only basis for accusing someone of using AI. Some specific weak spots:

- The statistical agent uses GPT-2, which is small and English-only. Text from much stronger models is closer to human text under GPT-2, and paraphrasing lowers its scores further.
- Everything is trained on MAGE. Performance on other genres, other languages or newer models will be lower; the unseen-domain results above give a sense of how much.
- Very short texts are hard for every method. Under 25 words the detector refuses to answer, and under about 100 words the reliabilities are low.
- Heavily edited AI text, and human text that was polished with an AI tool, sit in a genuinely grey area that no threshold resolves.

## References

- Bao, G. et al. (2024). Fast-DetectGPT: Efficient zero-shot detection of machine-generated text via conditional probability curvature. ICLR.
- Li, Y. et al. (2024). MAGE: Machine-generated text detection in the wild. ACL.
- Mitchell, E. et al. (2023). DetectGPT: Zero-shot machine-generated text detection using probability curvature. ICML.
- Covington, M. and McFall, J. (2010). Cutting the Gordian knot: the moving-average type-token ratio (MATTR). Journal of Quantitative Linguistics.

## Licence

MIT. See [LICENSE](LICENSE).
