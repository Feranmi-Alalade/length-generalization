"""Baseline architecture configuration; save as config/addition.py in nanoGPT."""
from model import GPTConfig

model_config = GPTConfig(
    block_size=64,
    vocab_size=14,
    n_layer=4,
    n_head=4,
    n_embd=128,
    dropout=0.0,
    bias=False,
)
