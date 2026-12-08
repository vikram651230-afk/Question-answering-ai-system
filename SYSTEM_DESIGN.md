# Question Answering AI System: system design

Extractive question answering over one or more passages, using a DistilBERT model fine-tuned on SQuAD.
Brief ref: NX-NLP-2026-018 (Verbalis AI).

## 1. Architecture

```
 Browser (static/js/app.js)                Flask (app.py)                    QAEngine (question_answering_engine.py)
 ┌──────────────────────────┐   JSON    ┌───────────────────────┐   call   ┌──────────────────────────────┐
 │ passages (tabs)          │ ───────▶  │ GET  /              UI│ ───────▶ │ tokenizer  (fast, offsets)   │
 │ question + answer count  │           │ GET  /api/health      │          │ DistilBERT + QA head (torch) │
 │ highlighted reading view │ ◀───────  │ POST /api/answer      │ ◀─────── │ span ranking + confidence    │
 │ ranked answer cards      │           │ validation + errors   │  answers └──────────────────────────────┘
 └──────────────────────────┘           └───────────────────────┘                    ▲
                                                                                     │ loaded once at start-up
                                                                      models/distilbert_squad_model/
                                                                      (saved by notebook or train.py)
```

One process, one model held in memory. The model is loaded when the app starts, so there is no retraining and no per-request load (brief 4.5, 4.6).

## 2. Request flow

1. The UI sends `{question, contexts[], top_k}` to `POST /api/answer`.
2. Flask validates it (empty question, no passages, `top_k` outside 1 to 10, size limits) and returns a clear 400 message if it fails.
3. `QAEngine.answer` runs the pipeline below and returns ranked answers.
4. The UI maps each answer's character offsets back onto its passage and highlights it, with a card for each answer.

## 3. Answer pipeline (`question_answering_engine.py`)

| Step | What happens | Brief |
|---|---|---|
| Tokenise | Question and each passage go through the same Hugging Face tokenizer. Passages longer than 384 tokens are split into windows with a 128-token stride. | 4.1 |
| Encode | DistilBERT turns every window into contextual token embeddings. | 4.2 |
| Score | The QA head gives each token a start logit and an end logit. Question, padding and special tokens are masked out. | 4.3 |
| Candidates | The 20 best start and 20 best end tokens per window are paired. Pairs with end before start or longer than 30 tokens are dropped. | 4.4 |
| Rank | Spans are deduplicated across overlapping windows (best score kept) and ranked by start+end logit. Overlapping spans in the same passage are removed, so the list holds different answers. | 4.4 |
| Confidence | Softmax over the candidate pool's scores gives each answer's share of probability. | 4.4 |
| Return | Top `top_k` answers with text, confidence, raw score, passage index and character offsets. | 4.5, 5 |

## 4. API

`POST /api/answer`
```json
{ "question": "Who created Python?", "contexts": ["Python is ... Guido van Rossum."], "top_k": 3 }
```
```json
{ "question": "Who created Python?",
  "answers": [ { "rank": 1, "text": "Guido van Rossum", "confidence": 0.93, "score": 14.2,
                 "context_index": 0, "start": 52, "end": 68 } ],
  "windows": 1, "latency_ms": 41.3 }
```
`GET /api/health` returns model name, whether it is the fine-tuned model, device and limits.

## 5. Design decisions

- **Custom engine instead of `pipeline("question-answering")`.** On transformers 5.x (the version in the notebook) the QA pipeline is no longer in `SUPPORTED_TASKS`. Using `AutoTokenizer` + `AutoModelForQuestionAnswering` works on 4.x and 5.x and gives control over ranking, multiple passages and windows.
- **Sliding windows.** Passages over 384 tokens are no longer truncated. The notebook's evaluation loop truncated them, which loses answers in long documents.
- **Original casing.** Answers are sliced from the passage using token offsets, so "Guido van Rossum" keeps its capitals. Decoding token ids, as the notebook does, returns lowercase text because the tokenizer is uncased.
- **Overlap removal.** Without it the top 5 would be near-copies ("Guido", "Guido van", "Guido van Rossum").
- **Model loaded once.** Keeps requests to tens of milliseconds on CPU for short passages.
- **No framework on the front end.** Plain HTML, CSS and JS: nothing to build, easy to read and run.

## 6. Limits and trade-offs

- The notebook fine-tunes on **SQuAD v1.1**, which has no unanswerable questions. The model always returns its best span, even when the passage has no answer. Low confidence is the warning sign. Fine-tuning on SQuAD v2 with a no-answer threshold would fix this.
- Confidence is relative to the candidate pool, not a calibrated probability.
- Input caps: 500 characters for the question, 60,000 per passage, 10 passages.
- Flask's development server is single-process. For production run behind gunicorn with one worker per CPU core (or GPU), and cache or batch requests if traffic grows.
- Answers are spans copied from the text; the model cannot summarise or combine facts across sentences.
