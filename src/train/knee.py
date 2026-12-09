import random
import time

import numpy as np
import torch
from models.backbone import backbone, training_mode
from torch.utils.data import DataLoader

from data.knee import ImageRecords
from train.storage import put, seal, valid


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(frame, cfg, train=False):
    return DataLoader(
        ImageRecords(frame, cfg["size"], train), batch_size=cfg["batch_size"], shuffle=train, num_workers=0
    )


def predict(model, frame, cfg, device):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x.to(device)).flatten().cpu().numpy() for x, _ in loader(frame, cfg)])


def setup(frame, cfg, device, seed):
    seed_all(seed)
    model = backbone(cfg["backbone"]).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    weight = float((frame.label_bin == 0).sum() / (frame.label_bin == 1).sum())
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    return model, optimizer, loss


def step(model, opt, loss, batch, device):
    x, y = batch
    opt.zero_grad(set_to_none=True)
    error = loss(model(x.to(device)).flatten(), y.to(device))
    error.backward()
    opt.step()


def state(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith(("layer4.", "fc.", "features.8.", "classifier."))
    }


def estimate(frame, cfg, device, plans, path):
    """Time train+decode and an epoch checkpoint on the actual output filesystem."""
    if not plans:
        return
    model, opt, loss = setup(frame, cfg, device, 42)
    training_mode(model)
    batches = iter(loader(frame, cfg, True))
    step(model, opt, loss, next(batches), device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    sync()
    start = time.monotonic()
    for _ in range(3):
        step(model, opt, loss, next(batches), device)
    sync()
    seconds = (time.monotonic() - start) / 3
    start = time.monotonic()
    weights = state(model)
    put(path, lambda p: torch.save(dict(best=weights, current=weights, optimizer=opt.state_dict()), p))
    seal(path)
    elapsed = time.monotonic() - start
    path.unlink()
    path.with_suffix(path.suffix + ".sha256").unlink()
    projection = sum(epochs * (np.ceil(n / cfg["batch_size"]) * seconds + elapsed * 1.4) for n, epochs in plans) * 1.2
    print(f"Estimate {projection / 60:.1f} minutes on {device} for remaining fits (epoch cap).", flush=True)
    if projection > 3600:
        raise RuntimeError(
            "Above one hour. Stop and ask the project owner to approve longer runtime or a revised protocol."
        )


def fit(train, val, cfg, device, seed, folder, epochs=None):
    seed_all(seed)
    model, opt, loss = setup(train, cfg, device, seed)
    checkpoint = folder / "epoch.pt"
    current, best_epoch, best_loss, best = 0, 0, float("inf"), None
    if valid(checkpoint):
        snap = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(snap["model"], strict=False)
        opt.load_state_dict(snap["opt"])
        current, best_epoch, best_loss, best = (snap[k] for k in ("epoch", "best_epoch", "best_loss", "best"))
    for ep in range(current + 1, (epochs or cfg["epochs"]) + 1):
        if val is not None and current - best_epoch >= cfg["patience"]:
            break
        seed_all(seed + ep)
        training_mode(model)
        for batch in loader(train, cfg, True):
            step(model, opt, loss, batch, device)
        current = ep
        if val is not None:
            pred = predict(model, val, cfg, device)
            error = loss(
                torch.tensor(pred, device=device),
                torch.tensor(val.label_bin.to_numpy(), dtype=torch.float32, device=device),
            ).item()
        else:
            error = 0.0
        if not np.isfinite(error):
            raise ValueError("Nonfinite training result")
        latest = state(model)
        if val is None or error < best_loss:
            best_loss, best_epoch, best = error, ep, latest
        snap = dict(model=latest, opt=opt.state_dict(), epoch=ep, best=best, best_epoch=best_epoch, best_loss=best_loss)
        put(checkpoint, lambda p, snap=snap: torch.save(snap, p))
        seal(checkpoint)
    model.load_state_dict(best, strict=False)
    return model, best_epoch


def clear_checkpoint(folder):
    for name in ["epoch.pt", "epoch.pt.sha256"]:
        (folder / name).unlink(missing_ok=True)
