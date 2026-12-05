"""Train a randomly initialized nanoGPT on independent addition examples.

Place in the nanoGPT root beside model.py and addition_dataset.py.
Uses only the supplied training file; official test files are never opened.
"""
import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from addition_dataset import AdditionDataset, collate_addition, IGNORE_INDEX, VOCAB_SIZE
from model import GPT
from config.addition import model_config


def split_dataset(dataset, val_fraction=0.05, seed=0):
    """Keep repeated and commuted operand pairs in the same internal split."""
    groups = {}
    for i, expression in enumerate(dataset.examples):
        a, b = map(int, expression.split('=')[0].split('+'))
        groups.setdefault(tuple(sorted((a, b))), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, round(len(dataset) * val_fraction))
    val, train = [], []
    for key in keys:
        (val if len(val) < target else train).extend(groups[key])
    if not train or not val:
        raise ValueError('Need nonempty training and validation splits.')
    return Subset(dataset, sorted(train)), Subset(dataset, sorted(val))


def learning_rate(step, total_steps, warmup_steps, peak, minimum):
    """Linear warmup followed by cosine decay; step starts at 1."""
    if step <= warmup_steps:
        return peak * step / warmup_steps
    if total_steps == warmup_steps + 1:
        return minimum
    # With no warmup, start at peak on the first update.
    start = max(1, warmup_steps)
    progress = (step - start) / max(1, total_steps - start)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.no_grad()
def validation_loss(model, loader, device):
    """Teacher-forced loss, weighted by the number of unmasked targets."""
    model.eval()
    total, tokens = 0.0, 0
    for x, y in loader:
        count = int((y != IGNORE_INDEX).sum())
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total += float(loss) * count
        tokens += count
    model.train()
    return total / tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/addition/train.txt')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--position-mode', choices=['fixed', 'shifted'], default='fixed')
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu', 'mps'])
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--max-steps', type=int, default=5000)
    parser.add_argument('--warmup-steps', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--min-lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--val-fraction', type=float, default=0.05)
    args = parser.parse_args()
    if not (0 < args.val_fraction < 1 and 0 <= args.warmup_steps < args.max_steps
            and 0 < args.min_lr <= args.lr and args.grad_clip > 0
            and args.weight_decay >= 0 and min(args.batch_size, args.log_every, args.eval_every) > 0):
        parser.error('Invalid training hyperparameters.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Use --device cpu only for a small check.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable.')
    device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    # Separate RNG for data shuffling, so later model changes need not change batch order.
    generator = torch.Generator().manual_seed(args.seed)
    # Independent CPU RNG: position sampling never alters the data shuffle.
    offset_generator = torch.Generator().manual_seed(args.seed + 100_000)
    max_offset = 32
    dataset = AdditionDataset(args.data)
    train, val = split_dataset(dataset, args.val_fraction, seed=0)
    if len(train) < args.batch_size:
        parser.error('Training split smaller than batch size.')
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              generator=generator, collate_fn=collate_addition,
                              drop_last=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_addition, num_workers=0)
    if model_config.vocab_size != VOCAB_SIZE:
        raise ValueError('Model vocabulary must match tokenizer.')
    if model_config.block_size < 34:
        raise ValueError('Context must accommodate 10-digit OOD expressions.')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)  # Prevent accidental overwrite of an existing run.
    synchronize(device)
    start_time = time.perf_counter()
    model = GPT(model_config).to(device)  # random initialization; no pretrained weights
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = model.configure_optimizers(args.weight_decay, args.lr,
                                           (0.9, 0.95), device.type)
    metadata = dict(args=vars(args), model_config=asdict(model_config),
                    train_examples=len(train), val_examples=len(val), split_seed=0,
                    parameters=n_params, torch_version=str(torch.__version__),
                    precision='float32', optimizer='AdamW', betas=[0.9, 0.95],
                    hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type,
                    checkpoint_selection='fixed final step',
                    max_position_offset=max_offset if args.position_mode == 'shifted' else 0)
    (out / 'run_config.json').write_text(json.dumps(metadata, indent=2))
    print(f'Train: {len(train):,} | Validation: {len(val):,} | Parameters: {n_params:,}', flush=True)
    print(f'Device: {metadata["hardware"]} | Seed: {args.seed} | Positions: {args.position_mode}', flush=True)
    model.train()
    iterator = iter(train_loader)
    window_loss, window_tokens, clipped_steps = 0.0, 0, 0
    examples_seen, target_tokens_seen = 0, 0
    with (out / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['step', 'train_loss', 'val_loss', 'lr',
                                                    'grad_norm', 'clipped_steps_total', 'examples_seen',
                                                    'target_tokens_seen', 'elapsed_seconds'])
        writer.writeheader()
        for step in range(1, args.max_steps + 1):
            try:
                x, y = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                x, y = next(iterator)
            count = int((y != IGNORE_INDEX).sum())
            examples_seen += x.size(0)
            target_tokens_seen += count
            x, y = x.to(device), y.to(device)
            lr = learning_rate(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            # Same position-ID shape and lookup in both experimental conditions.
            b, t = x.shape
            if args.position_mode == 'shifted':
                if t + max_offset > model_config.block_size:
                    raise ValueError('Shifted position IDs would exceed the embedding table.')
                offsets = torch.randint(0, max_offset + 1, (b, 1), generator=offset_generator)
            else:
                offsets = torch.zeros((b, 1), dtype=torch.long)
            position_ids = torch.arange(t, device=device)[None, :] + offsets.to(device)
            _, loss = model(x, y, position_ids=position_ids)
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f'Non-finite training loss at step {step}')
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                                            error_if_nonfinite=True))
            clipped_steps += int(grad_norm > args.grad_clip)
            optimizer.step()
            window_loss += loss_value * count
            window_tokens += count
            check_val = step % args.eval_every == 0 or step == args.max_steps
            if step % args.log_every == 0 or check_val or step == 1:
                val_loss = validation_loss(model, val_loader, device) if check_val else None
                synchronize(device)
                elapsed = time.perf_counter() - start_time
                mean_loss = window_loss / window_tokens
                writer.writerow(dict(step=step, train_loss=mean_loss, val_loss=val_loss, lr=lr,
                                     grad_norm=grad_norm, clipped_steps_total=clipped_steps,
                                     examples_seen=examples_seen, target_tokens_seen=target_tokens_seen,
                                     elapsed_seconds=elapsed))
                handle.flush()
                message = f'Step {step:5d} | train loss {mean_loss:.4f}'
                if val_loss is not None:
                    message += f' | val loss {val_loss:.4f}'
                print(message + f' | lr {lr:.2e} | elapsed {elapsed:.1f}s', flush=True)
                window_loss, window_tokens = 0.0, 0
    torch.save(dict(model=model.state_dict(), model_config=asdict(model_config),
                    seed=args.seed, step=args.max_steps, position_mode=args.position_mode), out / 'checkpoint.pt')
    synchronize(device)
    seconds = time.perf_counter() - start_time
    summary = dict(parameters=n_params, steps=args.max_steps, position_mode=args.position_mode, examples_seen=examples_seen,
                   target_tokens_seen=target_tokens_seen, clipped_steps=clipped_steps,
                   elapsed_seconds=seconds, gpu_hours=seconds / 3600 if device.type == 'cuda' else None,
                   timing='wall clock: model initialization, training, validation and checkpoint; excludes data setup and official test evaluation')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Finished. Checkpoint: {out / "checkpoint.pt"} | elapsed {seconds:.1f}s', flush=True)


if __name__ == '__main__':
    main()
