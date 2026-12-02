#!/usr/bin/env python3
"""Generate the addition dataset for the length-generalization assignment.

Writes three text files, one example per line in the form  a+b=c :

  train.txt     50,000 examples, operands of 1 to 5 digits
  test_id.txt   in-distribution test, operands of 1 to 5 digits, disjoint from train
  test_ood.txt  out-of-distribution test, longer operand has 6 to 10 digits

The "length" of an example is the number of digits of its longer operand.
Test sets are stratified by length so accuracy can be reported per operand
length: 200 unique pairs per length in test_id.txt (20 for one-digit pairs) and
400 per length in test_ood.txt. No test pair occurs in train.txt.

The output is deterministic for a given --seed. Usage:

    python make_addition_data.py --out data
"""
import argparse
import os
import random

TRAIN_LENGTHS = range(1, 6)    # 1..5 digits
OOD_LENGTHS = range(6, 11)     # 6..10 digits


def sample_number(n_digits, rng):
    """Uniform integer with exactly n_digits digits (0 counts as one digit)."""
    low = 0 if n_digits == 1 else 10 ** (n_digits - 1)
    return rng.randint(low, 10 ** n_digits - 1)


def sample_pair_with_length(length, rng):
    """Pair whose longer operand has `length` digits; the other has 1..length."""
    a = sample_number(length, rng)
    b = sample_number(rng.randint(1, length), rng)
    return (a, b) if rng.random() < 0.5 else (b, a)


def stratified_test(lengths, per_length, rng):
    pairs = []
    for length in lengths:
        # only 100 one-digit pairs exist: hold out 20 and leave the rest for training
        target = min(per_length, 20) if length == 1 else per_length
        seen, attempts = set(), 0
        while len(seen) < target and attempts < per_length * 200:
            seen.add(sample_pair_with_length(length, rng))
            attempts += 1
        pairs.extend(sorted(seen))
    return pairs


def write(path, pairs):
    with open(path, "w") as f:
        for a, b in pairs:
            f.write(f"{a}+{b}={a + b}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="data", help="output directory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=50_000)
    p.add_argument("--per-length", type=int, default=400,
                   help="test pairs per operand length")
    args = p.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    test_id = stratified_test(TRAIN_LENGTHS, args.per_length // 2, rng)
    test_ood = stratified_test(OOD_LENGTHS, args.per_length, rng)
    held_out = set(test_id)

    # Training pairs: each operand's digit count is uniform in 1..5.
    # Sampled with replacement (there are only 100 one-digit pairs),
    # always excluding the in-distribution test pairs.
    train = []
    while len(train) < args.n_train:
        pair = (sample_number(rng.choice(TRAIN_LENGTHS), rng),
                sample_number(rng.choice(TRAIN_LENGTHS), rng))
        if pair not in held_out:
            train.append(pair)

    write(os.path.join(args.out, "train.txt"), train)
    write(os.path.join(args.out, "test_id.txt"), test_id)
    write(os.path.join(args.out, "test_ood.txt"), test_ood)

    assert not held_out & set(train), "test pairs leaked into train"
    print(f"train.txt     {len(train):>6} examples")
    print(f"test_id.txt   {len(test_id):>6} examples (lengths 1-5)")
    print(f"test_ood.txt  {len(test_ood):>6} examples (lengths 6-10)")


if __name__ == "__main__":
    main()
