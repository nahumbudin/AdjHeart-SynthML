import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from synth_models import HammondNet, UniversalSynthNet
from universal_dataset import UniversalSynthDataset, load_param_specs

def fmt_hms(seconds: float) -> str:
    hrs, rem = divmod(max(0, int(seconds)), 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"

def _compute_loss_and_metrics(arch: str, model, specs, raw_targets, mins, spans, reg_fn, cls_fn):
    if arch == "hammond":
        db_true = (raw_targets[:, :9] - mins[:9]) / spans[:9]
        perc_true = raw_targets[:, 9].long()
        pred_db, pred_perc = model(specs)
        loss = 10.0 * reg_fn(pred_db, db_true) + 0.25 * cls_fn(pred_perc, perc_true)

        pred_vals = torch.round(pred_db.float() * spans[:9] + mins[:9])
        err = torch.abs(pred_vals - raw_targets[:, :9]).mean(dim=1).sum().item()
        acc = (pred_perc.argmax(dim=1) == perc_true).sum().item()
        return loss, err, acc
    else:
        norm_true = (raw_targets - mins) / spans
        pred_norm = model(specs)
        loss = 10.0 * reg_fn(pred_norm, norm_true)
        pred_vals = torch.round(pred_norm.float() * spans + mins)
        # Mean normalized error (%) across all parameters
        pct_err = (torch.abs(pred_vals - raw_targets) / spans).mean(dim=1).sum().item() * 100.0
        return loss, pct_err, 0.0

def run_training_session(
    arch: str, csv_path: Path, config_dir: Path, npy_dir: Path, ckpt_path: Path,
    epochs: int, batch_size: int, lr: float, stop_flag_fn, on_log, on_epoch_end, on_complete,
):
    param_specs = load_param_specs(config_dir, csv_path)
    dataset = UniversalSynthDataset(csv_path, npy_dir, param_specs)

    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    n_test = n_total - n_train - n_val

    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=gen)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    in_ch = dataset.specs[0].shape[0]

    if use_cuda:
        dataset.specs = [s.to(device) for s in dataset.specs]
        dataset.targets = [t.to(device) for t in dataset.targets]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = (
        HammondNet(in_channels=in_ch)
        if arch == "hammond"
        else UniversalSynthNet(num_params=len(param_specs), in_channels=in_ch)
    ).to(device)

    mins = torch.tensor([p["min"] for p in param_specs], device=device)
    spans = torch.tensor([max(1e-6, p["max"] - p["min"]) for p in param_specs], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    reg_fn, cls_fn = nn.SmoothL1Loss(), nn.CrossEntropyLoss()

    on_log(f"Arch: {arch} | Params: {len(param_specs)} | Samples: {n_total} on {device}")
    best_val, ep_times, t_start = float("inf"), [], time.time()

    for ep in range(1, epochs + 1):
        if stop_flag_fn():
            break
        ep_t0 = time.time()
        model.train()
        for specs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                loss, _, _ = _compute_loss_and_metrics(arch, model, specs, targets, mins, spans, reg_fn, cls_fn)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        v_loss, v_err, v_acc, cnt = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for specs, targets in val_loader:
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    loss, err, acc = _compute_loss_and_metrics(arch, model, specs, targets, mins, spans, reg_fn, cls_fn)
                v_loss += loss.item() * specs.size(0)
                v_err += err
                v_acc += acc
                cnt += specs.size(0)

        v_loss, v_err, v_acc = v_loss / cnt, v_err / cnt, (v_acc / cnt) * 100.0
        scheduler.step(v_loss)
        if v_loss < best_val:
            best_val = v_loss
            torch.save({"arch": arch, "param_specs": param_specs, "state_dict": model.state_dict()}, ckpt_path)

        ep_dur = time.time() - ep_t0
        ep_times.append(ep_dur)
        eta_str = fmt_hms((sum(ep_times) / len(ep_times)) * (epochs - ep))
        metric_str = f"Drawbar Err: {v_err:.2f} | Perc Acc: {v_acc:.1f}%" if arch == "hammond" else f"Avg Param Err: {v_err:.1f}%"
        on_epoch_end(ep, f"Epoch {ep:02d}/{epochs} [{ep_dur:.1f}s] | Val Loss: {v_loss:.4f} | {metric_str}", eta_str)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        t_err, t_acc, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for specs, targets in test_loader:
                _, err, acc = _compute_loss_and_metrics(arch, model, specs, targets, mins, spans, reg_fn, cls_fn)
                t_err += err
                t_acc += acc
                cnt += specs.size(0)
        tot = fmt_hms(time.time() - t_start)
        res = f"Drawbar Err: {t_err/cnt:.2f}/8 | Perc Acc: {t_acc/cnt*100:.1f}%" if arch == "hammond" else f"Avg Param Err: {t_err/cnt:.1f}%"
        on_complete(f"TEST SET ({tot}) -> {res} | Saved: {ckpt_path.name}")
