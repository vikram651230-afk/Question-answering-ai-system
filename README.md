# Question Answering AI System

An extractive question answering web app. Paste one or more passages, ask a question, and get a ranked list of answers with confidence scores, highlighted in the original text. A Flask backend serves a fine-tuned DistilBERT model to a plain HTML/CSS/JS front end.

Built for technical assessment **NX-NLP-2026-018** (Verbalis AI, NLP Engineer). Architecture and design decisions are in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md).

---

## Contents

1. [Features](#features)
2. [Tech stack](#tech-stack)
3. [How it works](#how-it-works)
4. [Setup and run](#setup-and-run)
5. [Using the app](#using-the-app)
6. [API reference](#api-reference)
7. [Configuration](#configuration)
8. [Project structure](#project-structure)
9. [Fine-tuning the model](#fine-tuning-the-model)
10. [Testing](#testing)
11. [Model and results](#model-and-results)
12. [Brief requirements checklist](#brief-requirements-checklist)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)

---

## Features

- **Ranked answers.** Top 1 to 10 candidate answers per question (the user chooses), most confident first, each with a confidence score.
- **Highlighted in context.** Every answer is marked in the passage with its rank; clicking an answer card jumps to it.
- **Multiple passages.** Search several passages at once; each answer says which passage it came from.
- **Long and messy text.** Passages longer than the model's 384-token limit are read in overlapping windows, so answers late in a long document are not lost.
- **No retraining to reuse.** The fine-tuned model is saved to disk and loaded once when the app starts.
- **Clear errors.** Empty question, missing passage, invalid answer count or oversized input all return a plain-language message.
- **Fine-tuning script.** `train.py` fine-tunes on SQuAD or your own SQuAD-format dataset.
- **Tests.** 14 automated tests run offline using a tiny random model.

## Tech stack

| Layer | Tools |
|---|---|
| Model | DistilBERT (`distilbert-base-uncased`) fine-tuned on SQuAD v1.1 |
| ML libraries | PyTorch, Hugging Face Transformers, Datasets, Accelerate, Evaluate |
| Backend | Python 3.10+, Flask |
| Frontend | HTML, CSS, vanilla JavaScript (no build step) |
| Tests | pytest |

## How it works

```
question + passages
      │
      ▼
 1. Tokenise      same Hugging Face tokenizer for both; long passages split into
                  384-token windows with a 128-token overlap
 2. Encode        DistilBERT produces a contextual embedding for every token
 3. Score         QA head gives each passage token a start score and an end score
 4. Rank          best start/end pairs from all windows and passages become candidates;
                  duplicates and overlaps are dropped; sorted by combined score
 5. Return        token positions map back to characters, so answers keep the
                  original casing and can be highlighted in place
```

**Confidence** is each answer's share of probability among the candidate spans (a softmax over their scores). It is a relative score, not a calibrated probability.

## Setup and run

Requirements: Python 3.10 or newer. A GPU is optional; the app runs on CPU.

```bash
cd question-answering-ai-system
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Add the model.** Unzip `distilbert_squad_model.zip` (downloaded at the end of the notebook) so these files sit directly inside `models/distilbert_squad_model/`:

```
config.json   model.safetensors   tokenizer.json   tokenizer_config.json
```

**Start the app.**

```bash
python app.py
```

Open http://localhost:5000. The chip in the top right should read "Fine-tuned · distilbert · cpu" (or `cuda`).

*No saved model yet?* Either run `python train.py` to create one, or take a quick look with a public model (needs internet):

```bash
QA_FALLBACK_MODEL=distilbert-base-cased-distilled-squad python app.py
```

The chip then reads "Fallback model" so it is always clear which model is answering.

## Using the app

1. **Add text.** Paste a passage, or pick an example from "Load an example". Use **+** to add more passages and the tabs to switch between them.
2. **Ask.** Type a question and set how many answers you want with the **−** / **+** buttons.
3. **Find answers.** Answers appear on the right, ranked, with confidence bars. The passage shows them highlighted.
4. **Explore.** Click an answer card to jump to it in the passage. Click **Edit passage** to change the text and ask again.

Press **How it works** in the header for a short explanation of the pipeline.

## API reference

### `POST /api/answer`

Request:

```json
{
  "question": "Who created Python?",
  "contexts": ["Python is a high-level programming language created by Guido van Rossum."],
  "top_k": 3
}
```

Response:

```json
{
  "question": "Who created Python?",
  "answers": [
    { "rank": 1, "text": "Guido van Rossum", "confidence": 0.93, "score": 14.2,
      "context_index": 0, "start": 55, "end": 71 }
  ],
  "windows": 1,
  "latency_ms": 41.3
}
```

| Field | Meaning |
|---|---|
| `rank` | 1 is the most likely answer |
| `confidence` | share of probability among candidates, 0 to 1 |
| `score` | raw start+end logit sum (evidence strength) |
| `context_index` | which passage the answer is in (0-based) |
| `start`, `end` | character positions of the answer in that passage |
| `windows` | how many 384-token windows were read |

Errors return HTTP 400 with `{"error": "..."}`. Limits: question up to 500 characters, up to 10 passages of 60,000 characters each, `top_k` between 1 and 10.

### `GET /api/health`

Returns the loaded model, whether it is the fine-tuned model or a fallback, the device, and the input limits.

Example call:

```bash
curl -X POST localhost:5000/api/answer -H "Content-Type: application/json" \
  -d '{"question":"Who created Python?","contexts":["Python was created by Guido van Rossum."],"top_k":2}'
```

## Configuration

Environment variables, all optional:

| Variable | Default | Purpose |
|---|---|---|
| `QA_MODEL_PATH` | `models/distilbert_squad_model` | Folder with the saved model |
| `QA_FALLBACK_MODEL` | *(empty)* | Hub model to use if the folder is missing |
| `PORT` | `5000` | Port to serve on |

Engine settings (window size, stride, candidates per window, longest answer) are constants at the top of `question_answering_engine.py`.

## Project structure

```
question-answering-ai-system/
├── app.py                         Flask routes and input validation
├── question_answering_engine.py   tokenise, encode, rank spans, confidence
├── train.py                       fine-tune on SQuAD or a custom dataset
├── requirements.txt
├── SYSTEM_DESIGN.md               architecture, API, design decisions
├── templates/index.html           page layout
├── static/css/app.css             styles (light and dark mode)
├── static/js/app.js               UI logic
├── models/                        put distilbert_squad_model/ here
└── tests/                         pytest suite
```

## Fine-tuning the model

`train.py` repeats the notebook's recipe: 384-token windows, 128 stride, learning rate 2e-5, batch size 8, 2 epochs, mixed precision on GPU.

```bash
python train.py                                        # SQuAD v1.1 from the Hub
python train.py --max_train_samples 2000 --epochs 1    # quick smoke test
python train.py --train_file train.json --validation_file val.json   # your own data
```

Custom files must be JSON or JSON Lines with the SQuAD columns: `id`, `context`, `question`, and `answers = {"text": ["..."], "answer_start": [123]}`. The model is saved to `models/distilbert_squad_model/`, where the app picks it up. Training on SQuAD takes a while; use a GPU (the notebook used a Colab T4).

## Testing

```bash
pytest -q
```

The suite builds a tiny random DistilBERT model, so it needs no downloads or GPU. It checks the plumbing, not accuracy: ranking order, answer offsets matching the passage text, the `top_k` limit, no overlapping answers, long passages split into windows, multiple passages, messy whitespace, and API validation.

## Model and results

- **Base model:** `distilbert-base-uncased`, fine-tuned on `rajpurkar/squad` (87,599 training questions).
- **Validation (notebook, first 100 questions):** exact match 70.0, F1 79.1.
- The notebook also has a full 10,570-question evaluation cell; run it for final figures to quote in your report.

## Brief requirements checklist

| Brief | Requirement | Where |
|---|---|---|
| 4.1 | Same Hugging Face tokenizer for question and context | `question_answering_engine.py` |
| 4.2 | Contextual embeddings from a pretrained transformer | DistilBERT via Transformers |
| 4.3 | Fine-tuning with PyTorch and Datasets | notebook, `train.py` |
| 4.4 | Answer spans, confidence scores, ranked order | `question_answering_engine.py` |
| 4.5 | Save and reload model; user sets number of answers | `models/`, answer count control |
| 4.6 | Flask web app using the saved model | `app.py` |
| 5 | Ranked list of answers with confidence, from one or more passages | `/api/answer`, UI |
| 7 | Source code, report, README, screenshots, explanation video | code and README here; **report, screenshots and video still to make** |

## Troubleshooting

| Problem | Fix |
|---|---|
| `Model folder ... not found` on start | Put the model files in `models/distilbert_squad_model/`, set `QA_MODEL_PATH`, or use `QA_FALLBACK_MODEL` |
| Header chip says "Server offline" | The Flask app is not running or the page was opened from a different address |
| First question is slow | The first request warms up the model; later ones are much faster |
| "Port already in use" | Run with another port, e.g. `PORT=5001 python app.py` |
| Fonts look different offline | The page falls back to Georgia and system fonts; nothing breaks |
| Answers look wrong or irrelevant | Check the confidence; see the first limitation below |

## Limitations

- **Always answers.** The model was trained on SQuAD v1.1, which has no unanswerable questions, so it returns its best span even if the passage does not contain the answer. Low confidence is the warning sign. Training on SQuAD v2 with a no-answer threshold would fix this.
- **Extractive only.** Answers are copied from the text. The model cannot summarise or combine facts from different sentences.
- **Relative confidence.** Confidence compares candidates against each other and is not a calibrated probability.
- **Development server.** `python app.py` uses Flask's built-in server. For production, run behind gunicorn.