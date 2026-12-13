"""Paired development study. Supply the official local data and an existing sequence manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

LENGTH, WARM, WINDOW = 20000, 99, 10
SEEDS, FOLDS = (113, 419), (0, 1)
BATCH, BLOCK, EPOCHS = 32, 1000, 3
ARMS = ("raw", "causal_teacher", "future_teacher", "causal_student", "future_student", "focus", "contrast")
TESTED = tuple(a for a in ARMS if not a.endswith("_teacher"))
COLUMNS = [f"i{i}_{g}{j}" for i in range(2) for g, n in (("p",22), ("v",22), ("dp",4), ("dv",4))
           for j in range(n)] + [f"a{j}" for j in range(8)]


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"Different experiment at {path.name}")
        return
    path.with_suffix(".tmp").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    path.with_suffix(".tmp").replace(path)


def split(manifest, fold):
    rng = np.random.default_rng(4113+fold)
    pools = {}
    seen = set()
    for part, source, count in (("fit_train","train",192), ("fit_valid","valid",64),
                                ("valid","valid",192), ("train","train",96)):
        rows = [r for r in manifest["sequences"] if r["source"] == source and
                (r["fold"] == fold) == (part in {"valid","train"})]
        chosen = []
        for regime in range(3):
            pool = [r for r in rows if r["regime"] == regime]
            needed = count//3 + (regime < count%3)
            for i in rng.permutation(len(pool)):
                row = pool[i]
                identity = tuple(row["component"])
                if identity not in seen:
                    chosen.append(row)
                    seen.add(identity)
                    needed -= 1
                    if not needed:
                        break
            if needed:
                raise ValueError("Insufficient independent components")
        pools[part] = chosen
    return pools


def load(files, rows):
    x = np.empty((len(rows), LENGTH, 112), np.float32)
    y = np.empty((len(rows), LENGTH, 2), np.float32)
    mask = np.zeros((len(rows), LENGTH), bool)
    for i, row in enumerate(rows):
        table = files[row["source"]].read_row_group(row["row_group"])
        col = lambda name: table[name].to_numpy()
        if (table.num_rows != LENGTH or not np.all(col("seq_ix") == row["seq_ix"])
                or not np.array_equal(col("step_in_seq"), np.arange(LENGTH))
                or not np.array_equal(col("need_prediction"), np.arange(LENGTH) >= WARM)):
            raise ValueError("Misaligned sequence or prediction contract")
        x[i] = np.stack([col(n) for n in COLUMNS], -1)
        y[i] = np.stack([col("t0"), col("t1")], -1)
        if row["source"] == "valid":
            mask[i] = col("is_scored") & col("need_prediction")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite data")
    return [torch.as_tensor(z, device="cuda") for z in (x, y, mask)]


def moving(x, n):
    # Replicate the first observed value at the left boundary. No sequence crossing.
    padded = torch.cat((x[:, :1].expand(-1,n-1,-1), x), 1)
    return F.avg_pool1d(padded.transpose(1,2), n, stride=1).transpose(1,2)


def represent(x, arm):
    if arm == "contrast":
        return x + .25*(moving(x,4)-moving(x,64))
    if arm.endswith("_teacher"):
        future = arm == "future_teacher"
        stream = x.flip(1) if future else x
        past = torch.cat([stream[:,:1].expand(-1,WINDOW,-1), stream[:,:-WINDOW]], 1)
        history = moving(torch.cat((stream[:,:1],stream[:,:-1]), 1), WINDOW)
        extra = torch.cat((past,history), 2)
        return torch.cat((x, extra.flip(1) if future else extra), 2)
    return x


class Model(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(width, 96), nn.SiLU())
        self.gru = nn.GRU(96, 96, batch_first=True)
        self.head = nn.Linear(96, 2)

    def forward(self, x, state=None):
        h, state = self.gru(self.inp(x), state)
        return self.head(h).float(), state


@torch.no_grad()
def predict(model, x, arm):
    model.eval()
    out = []
    for batch in x.split(BATCH):
        frames = represent(batch, arm)
        state, parts = None, []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for chunk in frames.split(BLOCK, 1):
                y, state = model(chunk, state)
                parts.append(y)
        out.append(torch.cat(parts, 1))
    return torch.cat(out)


def train(model, data, arm, seed, soft=None):
    x, y, scored = data
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01, fused=True)
    steps = (len(x)//BATCH)*(LENGTH//BLOCK)*EPOCHS
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .002, total_steps=steps, pct_start=.1)
    rng = np.random.default_rng(seed)
    t = torch.arange(LENGTH, device=x.device)
    weight = y.clamp(-2,2).abs() * ((t>=WARM) & (t<LENGTH-WINDOW))[None,:,None]
    if arm == "focus":
        weight *= 1 + 3*scored[:,:,None].float()
    target = y.clamp(-2,2)
    if soft is not None:
        target = .4*target + .6*soft.clamp(-2,2)
    model.train()
    for epoch in range(EPOCHS):
        for ids in torch.as_tensor(rng.permutation(len(x)), device=x.device).split(BATCH):
            frames, state = represent(x[ids], arm), None
            truth, w = target[ids], weight[ids]
            for k, xx in enumerate(frames.split(BLOCK,1)):
                index = slice(k*BLOCK,(k+1)*BLOCK)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p, state = model(xx, state)
                state = state.detach()
                loss = (w[:,index]*(p-truth[:,index]).square()).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                schedule.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        print(arm, "epoch", epoch+1, "loss", round(loss.item(), 5), flush=True)


def check():
    torch.manual_seed(0)
    x = torch.randn(2, 128, 112)
    model = Model(112).eval()
    with torch.no_grad():
        for arm in TESTED:
            u = represent(x, arm)
            torch.testing.assert_close(u[:,:74], represent(x[:,:74], arm))
            y, _ = model(u)
            state = None
            for i in range(128):
                z, state = model(u[:,i:i+1], state)
                torch.testing.assert_close(y[:,i], z[:,0], atol=2e-6, rtol=2e-5)
        for arm, direction in (("causal_teacher",-1), ("future_teacher",1)):
            t = represent(x,arm)
            torch.testing.assert_close(t[:,50,112:224], x[:,50+direction*WINDOW])
            torch.testing.assert_close(t[:,50,224:], x[:,50+direction*torch.arange(1,WINDOW+1)].mean(1))
        torch.testing.assert_close(represent(x,"causal_teacher")[:,:74], represent(x[:,:74],"causal_teacher"))


def run(root, data, path):
    check()
    root.mkdir(exist_ok=True, parents=True)
    files = {s:pq.ParquetFile(data/f"{s}.parquet") for s in ("train","valid")}
    plan = json.loads(path.read_text())
    freeze(root/"protocol.json", dict(code=checksum(Path(__file__)), manifest=checksum(path),
                                      version=plan["version"], seeds=list(SEEDS), folds=list(FOLDS), arms=list(ARMS),
                                      test=list(TESTED), epochs=EPOCHS, block=BLOCK, batch=BATCH, torch=str(torch.__version__)))
    for fold in FOLDS:
        pools = split(plan, fold)
        sub = root/f"f{fold}"
        sub.mkdir(exist_ok=True)
        freeze(sub/"split.json", pools)
        print("loading", fold, flush=True)
        fit = load(files, pools["fit_train"]+pools["fit_valid"])
        for seed in SEEDS:
            labels = {}
            for arm in ARMS:
                start = time.monotonic()
                torch.manual_seed(seed)
                teacher = arm.endswith("_teacher")
                model = Model(336 if teacher else 112).cuda()
                name = f"{seed}_{arm}"
                weights = sub/(name+".pt")
                receipt = sub/(name+".json")
                if not receipt.exists():
                    train(model, fit, arm, seed, labels.get(arm))
                    torch.save(model.state_dict(), weights)
                    freeze(receipt,dict(weights=checksum(weights), seconds=round(time.monotonic()-start,3),
                                        updates=EPOCHS*(len(fit[0])//BATCH)*(LENGTH//BLOCK)))
                if json.loads(receipt.read_text())["weights"] != checksum(weights):
                    raise ValueError("Changed weights")
                model.load_state_dict(torch.load(weights, weights_only=True))
                if teacher:
                    labels[arm.replace("teacher","student")] = predict(model, fit[0], arm)
                print("done",fold,name,round(time.monotonic()-start,2),flush=True)
            del labels
        del fit
        for source in ("valid", "train"):
            x, y, mask = load(files,pools[source])
            np.savez(sub/(source+"_truth.npz"), y=y.cpu().numpy(), mask=mask.cpu().numpy())
            for seed in SEEDS:
                for arm in TESTED:
                    model = Model(112).cuda()
                    path_weights = sub/f"{seed}_{arm}.pt"
                    model.load_state_dict(torch.load(path_weights, weights_only=True))
                    p = predict(model,x,arm).cpu().numpy()
                    if not np.isfinite(p).all():
                        raise ValueError("Nonfinite output")
                    np.save(sub/f"{source}_{seed}_{arm}.npy",p)
            del x, y, mask
        print("complete",fold,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("datasets", type=Path)
    cli.add_argument("manifest", type=Path)
    args = cli.parse_args()
    run(args.output, args.datasets, args.manifest)
