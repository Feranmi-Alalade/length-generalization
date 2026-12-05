"""Greedy, EOS-terminated exact-match evaluation on the official addition tests.

Place beside nanoGPT model.py and addition_dataset.py. No training or tuning.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from addition_dataset import encode, decode, EOS_ID, VOCAB_SIZE
from model import GPT, GPTConfig

MAX_NEW_TOKENS = 12  # 11 possible sum digits + EOS; independent of true answer


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def read_examples(path):
    examples = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        question, answer = line.strip().split('=')
        a, b = question.split('+')
        examples.append((question + '=', answer, max(len(a), len(b))))
    return examples


@torch.inference_mode()
def generate_answers(model, prompts, device):
    """Prompts in a batch must have equal length; no padding or target supplied."""
    if not prompts or len({len(p) for p in prompts}) != 1:
        raise ValueError('Expected a nonempty batch of equal-length prompts.')
    x = torch.tensor([encode(p) for p in prompts], dtype=torch.long, device=device)
    prompt_len = x.size(1)
    if prompt_len + MAX_NEW_TOKENS - 1 > model.config.block_size:
        raise ValueError('Context too short for generation; no cropping allowed.')
    finished = torch.zeros(x.size(0), dtype=torch.bool, device=device)
    for _ in range(MAX_NEW_TOKENS):
        logits, _ = model(x)
        next_token = logits[:, -1, :].argmax(dim=-1)
        # Finished rows remain in batch for efficiency but cannot change their answer.
        next_token = torch.where(finished, EOS_ID, next_token)
        x = torch.cat((x, next_token[:, None]), dim=1)
        finished |= next_token.eq(EOS_ID)
        if bool(finished.all()):
            break
    outputs = []
    for ids in x[:, prompt_len:].cpu().tolist():
        ended = EOS_ID in ids
        answer_ids = ids[:ids.index(EOS_ID)] if ended else ids
        outputs.append((decode(answer_ids), ended))
    return outputs


def evaluate_file(model, path, split, device, batch_size):
    examples = read_examples(path)
    groups = defaultdict(list)
    for i, (prompt, answer, length) in enumerate(examples):
        groups[len(prompt)].append(i)
    predictions = [None] * len(examples)
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            outputs = generate_answers(model, [examples[i][0] for i in batch], device)
            for i, (prediction, ended) in zip(batch, outputs):
                prompt, target, length = examples[i]
                predictions[i] = dict(split=split, operand_length=length, prompt=prompt,
                                      target=target, prediction=prediction, eos=ended,
                                      correct=ended and prediction == target)
    return predictions


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['split'], row['operand_length'])].append(row)
    result = []
    for (split, length), group in sorted(groups.items()):
        correct = sum(row['correct'] for row in group)
        result.append(dict(split=split, operand_length=length, examples=len(group),
                           correct=correct, accuracy=correct / len(group),
                           missing_eos=sum(not row['eos'] for row in group)))
    return result


def write_csv(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-dir', default='data/addition')
    parser.add_argument('--device', choices=['cuda', 'cpu', 'mps'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS unavailable.')
    device = torch.device(args.device)
    checkpoint = Path(args.checkpoint)
    out = checkpoint.parent / 'evaluation'
    out.mkdir(exist_ok=False)  # Prevent accidental overwrite of an existing evaluation.
    synchronize(device)
    start = time.perf_counter()
    # Our own training script writes only state dictionaries and primitive metadata.
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = GPTConfig(**ckpt['model_config'])
    if config.vocab_size != VOCAB_SIZE:
        raise ValueError('Checkpoint vocabulary does not match tokenizer.')
    model = GPT(config)
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    data = Path(args.data_dir)
    rows = evaluate_file(model, data / 'test_id.txt', 'ID', device, args.batch_size)
    rows += evaluate_file(model, data / 'test_ood.txt', 'OOD', device, args.batch_size)
    stats = summarize(rows)
    for split, expected in [('ID', set(range(1, 6))), ('OOD', set(range(6, 11)))]:
        if {s['operand_length'] for s in stats if s['split'] == split} != expected:
            raise ValueError(f'Unexpected operand lengths in {split} test file.')
    write_csv(out / 'predictions.csv', rows)
    write_csv(out / 'accuracy_by_length.csv', stats)
    synchronize(device)
    seconds = time.perf_counter() - start
    summary = dict(seed=ckpt['seed'], step=ckpt['step'], checkpoint=str(checkpoint),
                   parameters=sum(p.numel() for p in model.parameters()),
                   decoding='greedy', require_eos=True, max_new_tokens=MAX_NEW_TOKENS,
                   device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type,
                   elapsed_seconds=seconds, gpu_hours=seconds / 3600 if device.type == 'cuda' else None)
    for split in ('ID', 'OOD'):
        subset = [s for s in stats if s['split'] == split]
        summary[split] = dict(macro_accuracy=sum(s['accuracy'] for s in subset) / len(subset),
                              micro_accuracy=sum(s['correct'] for s in subset) / sum(s['examples'] for s in subset))
    (out / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2))
    print('Split  Length  Correct/Total  Exact-match  Missing EOS')
    for s in stats:
        print(f"{s['split']:5}  {s['operand_length']:6}  {s['correct']:5}/{s['examples']:<5}  {s['accuracy']:11.2%}  {s['missing_eos']:11}")
    for split in ('ID', 'OOD'):
        print(f"{split} macro accuracy: {summary[split]['macro_accuracy']:.2%}")
    print(f'Evaluation time: {seconds:.2f}s | Files: {out}')


if __name__ == '__main__':
    main()
