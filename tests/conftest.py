"""Builds a tiny random DistilBERT QA model so the tests run offline and fast.
The answers are meaningless - the tests check the plumbing, not accuracy."""
import re
import pytest
from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForQuestionAnswering

from question_answering_engine import QAEngine

TEXT = ("Python is a high-level programming language created by Guido van Rossum. "
        "It supports object-oriented programming. Who created Python? What is it?") * 3


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    words = sorted(set(re.findall(r"\w+|[^\w\s]", TEXT.lower())))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    (d / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(d / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(d)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64,
                           n_layers=2, n_heads=2, max_position_embeddings=512)
    DistilBertForQuestionAnswering(cfg).save_pretrained(d)
    return str(d)


@pytest.fixture(scope="session")
def engine(tiny_model_dir):
    return QAEngine(tiny_model_dir)
