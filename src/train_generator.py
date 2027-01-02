"""Week 3: train the generator in two stages.

    python src/train_generator.py piano --data data/processed/pop1k7_tokens.npz     # how piano music goes
    python src/train_generator.py mood  --data data/processed/emopia_tokens.npz     # how valence and arousal change it

Each stage writes models/generator_<stage>.pt (best so far) and models/generator_<stage>_last.pt. If the machine
disconnects, run the same command with --resume. Stage "mood" starts from generator_piano.pt.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from generator import CONTEXT, UNKNOWN, Generator
from tokens import FIRST, KEYS, PEDAL, START, find_key

NOTES = CONTEXT // 4
KINDS = ("wait", "pitch", "velocity", "duration")


class Pieces:
    """All pieces on the GPU, end to end. A batch is a random stretch of music from each of several pieces."""

    def __init__(self, data, chosen, device):
        self.events = torch.from_numpy(data["events"].astype(np.int64)).to(device)
        self.begin = torch.from_numpy(data["begin"][:-1][chosen]).to(device)
        self.length = torch.from_numpy(np.diff(data["begin"])[chosen]).to(device)
        values = data["values"][chosen] if "values" in data else np.full((len(self.begin), 2), UNKNOWN, dtype=np.float32)
        self.values = torch.from_numpy(np.column_stack([values, np.where(data["major"][chosen], 9, 1)]).astype(np.float32)).to(device)
        home = torch.from_numpy(data["home"][chosen].astype(np.int64)).to(device)
        self.to_c = torch.where(home > 5, 12 - home, -home)         # the shortest way to C: 5 keys down to 6 up
        self.device, self.first = device, torch.from_numpy(FIRST).to(device)

    def batch(self, piece, random):
        """Returns input tokens, the tokens to predict (each one place later) and the two values."""
        n = len(piece)
        room = (self.length[piece] - NOTES).clamp(min=0)
        offset = (torch.rand(n, generator=random, device=self.device) * (room + 1)).long()
        index = offset[:, None] + torch.arange(NOTES, device=self.device)
        real = index < self.length[piece][:, None]
        events = self.events[(self.begin[piece][:, None] + index).clamp(max=len(self.events) - 1)]
        events[:, 0, 0] = 0
        # Move every piece to C. Its third is then always E in major and E flat in minor: the clue to valence is in plain sight.
        key = events[..., 1] + self.to_c[piece][:, None]
        key = torch.where(key < 0, key + 12, torch.where(key >= KEYS, key - 12, key))
        events[..., 1] = torch.where(events[..., 1] == PEDAL, PEDAL, key)
        target = (events + self.first).reshape(n, -1)
        tokens = F.pad(target, (1, 0), value=START)[:, :-1]
        return tokens, target.masked_fill(~real.repeat_interleave(4, dim=1), -100), self.values[piece]


def hide(values, random):
    """Sometimes keep valence, arousal or major/minor from the model. It then also learns music without them (see write())."""
    hidden = torch.rand(values.shape, generator=random, device=values.device) < 0.15
    hidden[:, 2] |= hidden[:, 0]        # major/minor gives valence away, so write() leaves out both at once: practise that
    return values.masked_fill(hidden, UNKNOWN)


@torch.no_grad()
def validate(model, pieces, batch, values=None):
    """Average error on music kept away from training, always on the same stretches. Also per kind of token."""
    model.eval()
    random = torch.Generator(device=pieces.device).manual_seed(0)
    total, count = torch.zeros(4, device=pieces.device), torch.zeros(4, device=pieces.device)
    for piece in torch.arange(len(pieces.begin), device=pieces.device).repeat(2).split(batch):
        tokens, target, real_values = pieces.batch(piece, random)
        with torch.autocast(pieces.device.type, torch.float16, enabled=pieces.device.type == "cuda"):
            logits = model(tokens, real_values if values is None else values(real_values))
        loss = F.cross_entropy(logits.float().transpose(1, 2), target, ignore_index=-100, reduction="none")
        total += loss.view(len(piece), -1, 4).sum(dim=(0, 1))
        count += (target != -100).view(len(piece), -1, 4).sum(dim=(0, 1))
    return (total.sum() / count.sum()).item(), (total / count).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["piano", "mood"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="models")
    parser.add_argument("--epochs", type=int, help="default: 40 for piano, 150 for mood")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, help="learning rate; default 4e-4 for piano, 1e-4 for mood")
    parser.add_argument("--patience", type=int, default=12, help="stop after this many epochs without improvement")
    parser.add_argument("--steps", type=int, help="stop early after this many steps (for timing or testing)")
    parser.add_argument("--start", help="model to start from; default: none for piano, generator_piano.pt for mood")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    piano = args.stage == "piano"
    epochs, rate = args.epochs or (40 if piano else 150), args.rate or (4e-4 if piano else 1e-4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out / f"generator_{args.stage}.pt", out / f"generator_{args.stage}_last.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    random = torch.Generator(device=device).manual_seed(1)
    file = np.load(args.data)
    data = {k: file[k] for k in file.files}
    if "home" not in data:
        keys = [find_key(data["events"][a:b]) for a, b in zip(data["begin"], data["begin"][1:])]
        data["home"], data["major"] = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    held_out = data["validation"] if "validation" in data else np.random.default_rng(42).random(len(data["begin"]) - 1) < 0.05
    train, validation = Pieces(data, ~held_out, device), Pieces(data, held_out, device)

    model = Generator(dropout=0.1 if piano else 0.2).to(device)
    start = args.start or (None if piano else out / "generator_piano.pt")
    if start and not args.resume:
        old = torch.load(start, map_location=device, weights_only=True)["model"]
        if old["mood.0.weight"].shape != model.mood[0].weight.shape:        # trained before major/minor was an input
            old["mood.0.weight"] = model.mood[0].weight.detach()
        model.load_state_dict(old)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    # One epoch = about as many notes as the data holds. Long pieces are visited more often, by their length.
    weight = train.length.clamp(min=NOTES).float()
    steps_per_epoch = max(1, math.ceil(weight.sum().item() / NOTES / args.batch))
    warm, total = 200 if piano else 50, epochs * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warm, 0.05 + 0.95 * 0.5 * (
        1 + math.cos(math.pi * min(1, s / total)))))
    epoch, step, best, since, log = 0, 0, float("inf"), 0, []
    if args.resume:
        s = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(s["model"]), optimizer.load_state_dict(s["optimizer"])
        scaler.load_state_dict(s["scaler"]), schedule.load_state_dict(s["schedule"])
        epoch, step, best, since, log = s["epoch"], s["step"], s["best"], s["since"], s["log"]
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} million values, {len(train.begin)} pieces to train, "
          f"{len(validation.begin)} to validate, {steps_per_epoch} steps per epoch, {device}", flush=True)

    while epoch < epochs and since < args.patience and not (args.steps and step >= args.steps):
        model.train()
        started, running, first_step = time.time(), torch.zeros((), device=device), step
        for _ in range(steps_per_epoch):
            piece = torch.multinomial(weight, args.batch, replacement=True, generator=random)
            tokens, target, values = train.batch(piece, random)
            with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                logits = model(tokens, hide(values, random))
            loss = F.cross_entropy(logits.float().transpose(1, 2), target, ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer), scaler.update(), schedule.step()
            running += loss.detach()
            step += 1
            if args.steps and step >= args.steps:
                break
        seconds, average = time.time() - started, running.item() / (step - first_step)
        if not math.isfinite(average):
            raise SystemExit("the training error is not a number any more; stopping")
        error, kinds = validate(model, validation, args.batch)
        epoch, since = epoch + 1, since + 1
        log.append(dict(epoch=epoch, train=average, validation=error, **dict(zip(KINDS, kinds)), seconds=seconds))
        if error < best:
            best, since = error, 0
            torch.save(dict(config=model.config, model=model.state_dict(), epoch=epoch, validation=error), best_path)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        schedule=schedule.state_dict(), epoch=epoch, step=step, best=best, since=since, log=log), last_path)
        (out / f"generator_{args.stage}_log.json").write_text(json.dumps(log, indent=1))
        print(f"epoch {epoch:3d}  train {average:.3f}  validation {error:.3f}{' *' if since == 0 else '  '}  "
              + "  ".join(f"{k} {v:.2f}" for k, v in zip(KINDS, kinds))
              + f"  {(step - first_step) / seconds:.1f} steps/s", flush=True)

    if not piano:
        # Does the model use its inputs? The error should rise when one is hidden, or when all are swapped between clips.
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])
        random_order = torch.Generator(device=device).manual_seed(0)
        without = lambda i: lambda v: v.index_fill(1, torch.tensor(i, device=device), UNKNOWN)
        for name, change in [("all inputs right", None), ("valence hidden", without([0])), ("arousal hidden", without([1])),
                             ("major/minor hidden", without([2])), ("everything hidden", without([0, 1, 2])),
                             ("everything swapped", lambda v: v[torch.randperm(len(v), generator=random_order, device=device)])]:
            print(f"validation error, {name}: {validate(model, validation, args.batch, change)[0]:.4f}")


if __name__ == "__main__":
    main()
