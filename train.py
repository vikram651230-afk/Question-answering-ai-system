"""
Fine-tune DistilBERT for extractive QA (brief section 4.3) and save it for the app.
Same recipe as the notebook, as a reusable script.

  python train.py                                   # SQuAD v1.1 from the Hub
  python train.py --train_file my_train.json --validation_file my_val.json
  python train.py --max_train_samples 2000 --epochs 1   # quick smoke test

Custom files: JSON Lines or JSON with the SQuAD columns
  id, title (optional), context, question,
  answers = {"text": ["..."], "answer_start": [123]}
"""
import argparse

import torch
from datasets import load_dataset
from transformers import (AutoModelForQuestionAnswering, AutoTokenizer,
                          DefaultDataCollator, Trainer, TrainingArguments)

p = argparse.ArgumentParser()
p.add_argument("--base_model", default="distilbert-base-uncased")
p.add_argument("--train_file"); p.add_argument("--validation_file")
p.add_argument("--output_dir", default="models/distilbert_squad_model")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--max_length", type=int, default=384)
p.add_argument("--stride", type=int, default=128)
p.add_argument("--max_train_samples", type=int)
args = p.parse_args()

if args.train_file:
    files = {"train": args.train_file}
    if args.validation_file:
        files["validation"] = args.validation_file
    ext = args.train_file.rsplit(".", 1)[-1]
    dataset = load_dataset("json" if ext in ("json", "jsonl") else ext, data_files=files)
else:
    dataset = load_dataset("rajpurkar/squad")
if "validation" not in dataset:
    dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)
    dataset["validation"] = dataset.pop("test")
if args.max_train_samples:
    dataset["train"] = dataset["train"].select(range(args.max_train_samples))

tokenizer = AutoTokenizer.from_pretrained(args.base_model)
model = AutoModelForQuestionAnswering.from_pretrained(args.base_model)


def preprocess(examples):
    inputs = tokenizer([q.strip() for q in examples["question"]], examples["context"],
                       max_length=args.max_length, truncation="only_second", stride=args.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True,
                       padding="max_length")
    offset_mapping = inputs.pop("offset_mapping")
    sample_map = inputs.pop("overflow_to_sample_mapping")
    starts, ends = [], []
    for i, offsets in enumerate(offset_mapping):
        answer = examples["answers"][sample_map[i]]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        seq = inputs.sequence_ids(i)
        c0 = seq.index(1)
        c1 = len(seq) - 1 - seq[::-1].index(1)
        if offsets[c0][0] > end_char or offsets[c1][1] < start_char:
            starts.append(0); ends.append(0)           # answer not in this window
        else:
            s = c0
            while s <= c1 and offsets[s][0] <= start_char:
                s += 1
            e = c1
            while e >= c0 and offsets[e][1] >= end_char:
                e -= 1
            starts.append(s - 1); ends.append(e + 1)
    inputs["start_positions"], inputs["end_positions"] = starts, ends
    return inputs


tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)

trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./checkpoints", eval_strategy="epoch", save_strategy="epoch",
        learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, num_train_epochs=args.epochs,
        weight_decay=0.01, logging_steps=500, save_total_limit=2,
        load_best_model_at_end=True, report_to="none", fp16=torch.cuda.is_available()),
    train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
    processing_class=tokenizer, data_collator=DefaultDataCollator(),
)
trainer.train()
trainer.save_model(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f"Saved model to {args.output_dir}")
