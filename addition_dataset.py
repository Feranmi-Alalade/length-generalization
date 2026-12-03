"""Character-level tokenization and independent-example batches for nanoGPT addition."""

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

CHARACTERS = "0123456789+="
STOI = {char: idx for idx, char in enumerate(CHARACTERS)}
ITOS = {idx: char for char, idx in STOI.items()}
EOS_ID = 12
PAD_ID = 13
VOCAB_SIZE = 14
# Matches ignore_index=-1 in the original nanoGPT model.py.
IGNORE_INDEX = -1
ITOS.update({EOS_ID: "<EOS>", PAD_ID: "<PAD>"})


def encode(text, add_eos=False):
    """Convert ordinary arithmetic characters to token IDs."""
    ids = [STOI[char] for char in text]
    if add_eos:
        ids.append(EOS_ID)
    return ids


def decode(ids):
    """Render token IDs, including special tokens, without hiding errors."""
    return "".join(ITOS[int(idx)] for idx in ids)


class AdditionDataset(Dataset):
    """Each line is an independent, normal-order addition expression."""

    def __init__(self, path):
        self.examples = [line.strip() for line in Path(path).read_text().splitlines()
                         if line.strip()]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        expression = self.examples[index]
        ids = torch.tensor(encode(expression, add_eos=True), dtype=torch.long)
        x = ids[:-1]
        y = ids[1:].clone()

        # With shifted targets, y[eq_index] is the first answer digit.
        eq_index = expression.index("=")
        y[:eq_index] = IGNORE_INDEX
        return x, y


def collate_addition(batch):
    """Right-pad inputs and ignore padded targets in the loss."""
    xs, ys = zip(*batch)
    x = pad_sequence(xs, batch_first=True, padding_value=PAD_ID)
    y = pad_sequence(ys, batch_first=True, padding_value=IGNORE_INDEX)
    return x, y


if __name__ == "__main__":
    import argparse
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/addition/train.txt")
    args = parser.parse_args()

    dataset = AdditionDataset(args.data)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_addition)
    x, y = next(iter(loader))
    print("Vocabulary size:", VOCAB_SIZE)
    print("Examples:", len(dataset))
    print("Input shape:", tuple(x.shape))
    print("Target shape:", tuple(y.shape))
    for i in range(len(x)):
        print("Input: ", decode(x[i]))
        print("Target:", decode(y[i][y[i] != IGNORE_INDEX]))
