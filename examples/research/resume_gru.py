"""Resume a small CPU GRU in the middle of a day. Use only trusted local checkpoints."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import platform

import torch
from torch import nn


DATA = "e392e3be042e7c0e58b48329a777206acb7f3400da95ee7cf405da5eb99d283e"
DAYS, BATCH, HIDDEN, FINAL = 96, 8, 12, 96


def observations(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DATA:
        raise ValueError("Use the pinned UCI 560 CSV from the boost study")
    rows = csv.DictReader(StringIO(raw.decode("latin-1")))
    series = torch.tensor(
        [float(next(rows)["Rented Bike Count"]) for _ in range((DAYS + 9) * 24)],
        dtype=torch.float64,
    )
    grid = torch.log1p(series) / 8
    return grid[23:-1].view(-1, 24, 1), grid[24:].view(-1, 24, 1)


def restore(path, expect):
    # Load the exact bytes that passed the external receipt check.
    raw = path.read_bytes()
    if not expect or sha256(raw).hexdigest() != expect:
        raise ValueError("Changed checkpoint or missing external receipt")
    state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if (
        state["source"] != sha256(Path(__file__).read_bytes()).hexdigest()
        or state["data"] != DATA
    ):
        raise ValueError("Training code or dataset mismatch")
    return state


def train(data, until, state=None):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(8700)
    rng = torch.Generator().manual_seed(8701)
    x, y = observations(data)
    gru = nn.GRU(1, HIDDEN, batch_first=True).double()
    head = nn.Linear(HIDDEN, 1).double()
    model = nn.ModuleList([gru, head])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, foreach=False)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=25, gamma=0.7)
    hidden = torch.zeros(1, BATCH, HIDDEN, dtype=torch.float64)
    order = torch.empty(0, dtype=torch.long)
    start = 0
    if state is not None:
        start = state["step"]
        model.load_state_dict(state["model"])
        schedule.load_state_dict(state["scheduler"])
        opt.load_state_dict(state["optimizer"])
        order, hidden = state["order"], state["hidden"]
        rng.set_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"])
    if not 0 <= start < until <= FINAL:
        raise ValueError("Resume strictly forward, up to 96 updates")
    for step in range(start, until):
        offset = (step % 4) * 6
        block = (step // 4 * BATCH) % DAYS
        if offset == 0:
            hidden.zero_()
            if block == 0:
                order = torch.randperm(DAYS, generator=rng)
        batch = order[block : block + BATCH]
        window = slice(offset, offset + 6)
        inputs = x[batch, window]
        mask = torch.rand(inputs.shape, dtype=torch.float64) >= 0.1
        opt.zero_grad(set_to_none=True)
        output, hidden = gru(inputs * mask, hidden.detach())
        loss = (head(output) - y[batch, window]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Training diverged")
        loss.backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        signal = head(gru(x[DAYS:])[0])
    return dict(
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        data=DATA,
        step=until,
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        scheduler=schedule.state_dict(),
        hidden=hidden.detach(),
        order=order,
        sampler=rng.get_state(),
        torch_rng=torch.get_rng_state(),
        predictions=signal,
    )


def compare(a, b):
    """Report maximum absolute error per state component. Discrete fields must match."""
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Tensor signature mismatch")
        if a.is_floating_point():
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("Nonfinite state")
            return float((a - b).abs().max())
        if not torch.equal(a, b):
            raise ValueError("Discrete tensor changed")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Different state fields")
        return max((compare(v, b[k]) for k, v in a.items()), default=0.0)
    elif isinstance(a, (list, tuple)):
        return max((compare(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    elif a != b:
        raise ValueError("Discrete state mismatch")
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--until", type=int, default=FINAL)
    parser.add_argument("--resume", nargs=2, metavar=("CHECKPOINT", "SHA256"))
    parser.add_argument("--reference", nargs=2, metavar=("CHECKPOINT", "SHA256"))
    args = parser.parse_args()
    state = restore(Path(args.resume[0]), args.resume[1]) if args.resume else None
    result = train(args.data, args.until, state)
    report = dict(
        os=platform.system(),
        torch=str(torch.__version__),
        start=state["step"] if state else 0,
        until=args.until,
        parent=args.resume[1] if args.resume else None,
    )
    if args.reference:
        ref = restore(Path(args.reference[0]), args.reference[1])
        report["max_abs"] = {k: compare(v, ref[k]) for k, v in result.items()}
    buffer = BytesIO()
    torch.save(result, buffer)
    raw = buffer.getvalue()
    with args.output.open("xb") as f:
        f.write(raw)
    print(json.dumps(dict(**report, sha256=sha256(raw).hexdigest()), allow_nan=False))


if __name__ == "__main__":
    main()
