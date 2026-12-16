"""Past-only HBN contrast-change reaction-time experiment.

Input manifest: subject, release, run, onset, rt, correct, eeg_path, sfreq.
eeg_path points to a NumPy .npy array of shape (channels, samples) containing
the continuous recording. A separate, audited BIDS conversion is needed before
training: onset is the contrast-change stimulus onset, not trial start.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


BANDS = ((4., 8.), (8., 13.), (13., 30.))
# Fixed EGI GSN 200 sensor groups, checked against the net channel map.
# The six summaries are scalp sensor aggregates, not source localization.
REGIONS = {
    "frontal": ("E22", "E15", "E14", "E25", "E11", "E124"),
    "central": ("E37", "E31", "E106", "E105", "Cz"),
    "parietal": ("E53", "E61", "E62", "E79", "E87"),
    "occipital": ("E72", "E75", "E76", "E83"),
    "temporal_left": ("E46", "E51", "E59"),
    "temporal_right": ("E109", "E98", "E92"),
}


def spectral_features(signal: np.ndarray, sfreq: float, names: list[str],
                      flicker_hz: tuple[float, float] | None = None) -> np.ndarray:
    """Return six regional vectors of log band power plus two stimulus frequencies.

    Flicker frequencies are intentionally not hard-coded: the caller must supply
    verified frequencies in the manifest or omit those two features.
    """
    if signal.ndim != 2 or signal.shape[0] != len(names):
        raise ValueError("EEG must be channels by samples with matching channel names")
    if sfreq < 64 or signal.shape[1] < sfreq:
        raise ValueError("Sampling rate/window too small for 4--30 Hz band power")
    sos = butter(4, [1., min(40., sfreq * .45)], btype="bandpass", fs=sfreq, output="sos")
    signal = sosfiltfilt(sos, signal, axis=-1)
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(signal.shape[1], int(2 * sfreq)), axis=-1)
    lookup = {name.casefold(): i for i, name in enumerate(names)}
    out = []
    for members in REGIONS.values():
        idx = [lookup[n.casefold()] for n in members if n.casefold() in lookup]
        if not idx:
            raise ValueError(f"No retained channel in region {members}")
        powers = []
        for lo, hi in BANDS:
            mask = (freqs >= lo) & (freqs < hi)
            powers.append(np.log10(np.maximum(np.mean(psd[idx][:, mask]), 1e-20)))
        if flicker_hz is not None:
            for f in flicker_hz:
                if f <= 0 or f >= sfreq / 2:
                    raise ValueError("Invalid flicker frequency")
                mask = np.abs(freqs - f) <= 1.
                powers.append(np.log10(np.maximum(np.mean(psd[idx][:, mask]), 1e-20)))
        out.append(powers)
    return np.asarray(out, dtype=np.float32)


def prepare(manifest: Path, output: Path, channels: Path, duration: float = 2.,
            flicker_hz: tuple[float, float] | None = None) -> None:
    """Extract strictly pre-change windows from audited event/recording manifest.

    No response or feedback epoch is used. Filtering is performed *within* the
    bounded window, so a noncausal filter cannot import post-change samples.
    """
    frame = pd.read_csv(manifest)
    required = {"subject", "release", "run", "onset", "rt", "correct", "eeg_path", "sfreq"}
    if required - set(frame):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(frame))}")
    names = json.loads(channels.read_text())
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("channels JSON must be a list of electrode names")
    cache: dict[str, np.ndarray] = {}
    rows = []
    frame = frame.sort_values(["release", "subject", "run", "onset"])
    for row in frame.itertuples(index=False):
        if not (np.isfinite(row.rt) and row.rt > 0 and np.isfinite(row.onset)):
            continue
        file = str(row.eeg_path)
        if file not in cache:
            cache[file] = np.load(file, mmap_mode="r")
        eeg = cache[file]
        stop = int(np.floor(float(row.onset) * float(row.sfreq)))
        start = stop - int(round(duration * float(row.sfreq)))
        if start < 0 or stop > eeg.shape[1]:
            continue
        window = np.asarray(eeg[:, start:stop], dtype=float)
        if not np.isfinite(window).all():
            continue
        features = spectral_features(window, float(row.sfreq), names, flicker_hz)
        rows.append((str(row.subject), str(row.release), str(row.run), float(row.onset),
                     float(row.rt), float(row.correct), features))
    if not rows:
        raise ValueError("No valid pre-change windows")
    meta = pd.DataFrame([r[:6] for r in rows], columns=["subject", "release", "run", "onset", "rt", "correct"])
    output.mkdir(parents=True, exist_ok=True)
    meta.to_csv(output / "trials.csv", index=False)
    np.save(output / "features.npy", np.stack([r[6] for r in rows]))
    (output / "feature_schema.json").write_text(json.dumps({"regions": list(REGIONS), "bands_hz": BANDS,
        "flicker_hz": flicker_hz, "window_seconds": duration,
        "anchor": "contrast change onset", "feature": "log10 mean PSD"}, indent=2))


def sequences(meta: pd.DataFrame, features: np.ndarray, history: int = 10):
    """Build lagged behavior and masked EEG histories within each subject/run."""
    if len(meta) != len(features) or features.ndim != 3:
        raise ValueError("Trial metadata and EEG features do not align")
    if meta.duplicated(["release", "subject", "run", "onset"]).any():
        raise ValueError("Duplicate events: audit source event matching")
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite EEG features")
    order = np.lexsort((meta.onset.to_numpy(), meta.run.astype(str).to_numpy(),
                        meta.subject.astype(str).to_numpy(), meta.release.astype(str).to_numpy()))
    m = meta.iloc[order].reset_index(drop=True)
    x = features[order]
    n, regions, channels = x.shape
    if history < 0:
        raise ValueError("history must be nonnegative")
    seq = np.zeros((n, history + 1, regions, channels), dtype=np.float32)
    mask = np.zeros((n, history + 1), dtype=bool)
    beh = np.zeros((n, 8), dtype=np.float32)
    groups = m.groupby(["release", "subject", "run"], sort=False).indices
    for ids in groups.values():
        ids = np.asarray(ids)
        for j, i in enumerate(ids):
            earlier = ids[max(0, j-history):j]
            current = np.r_[earlier, i]
            seq[i, -len(current):] = x[current]
            mask[i, -len(current):] = True
            previous = ids[max(0, j-5):j]
            valid = previous[np.isfinite(m.rt.to_numpy()[previous]) & (m.rt.to_numpy()[previous] > 0)]
            logs = np.log(m.rt.to_numpy()[valid]) if len(valid) else np.array([])
            beh[i] = [np.median(logs) if len(logs) else 0.,
                      np.mean(logs) if len(logs) else 0.,
                      np.std(logs) if len(logs) else 0.,
                      logs[-1] if len(logs) else 0.,
                      float(m.correct.iloc[valid[-1]]) if len(valid) and np.isfinite(m.correct.iloc[valid[-1]]) else 0.,
                      min(len(valid), 5) / 5.,
                      np.log1p(j),
                      np.log1p(float(m.onset.iloc[i]) - float(m.onset.iloc[ids[0]]))]
    return m, seq, mask, beh


def crossfit_behavior(b: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int = 5):
    n = min(folds, len(np.unique(groups)))
    if n < 2:
        raise ValueError("Need at least two development subjects for cross-fitting")
    oof = np.empty(len(y))
    for train, test in GroupKFold(n_splits=n).split(b, y, groups):
        scaler = StandardScaler().fit(b[train])
        model = Ridge(alpha=10.).fit(scaler.transform(b[train]), y[train])
        oof[test] = model.predict(scaler.transform(b[test]))
    scaler = StandardScaler().fit(b)
    model = Ridge(alpha=10.).fit(scaler.transform(b), y)
    return oof, scaler, model


def network(regions: int, bands: int, behavior: int, history: int):
    import torch
    from torch import nn

    class GraphResidual(nn.Module):
        def __init__(self):
            super().__init__()
            d = 32
            self.node = nn.Linear(bands, d)
            self.query = nn.Linear(d, d)
            self.key = nn.Linear(d, d)
            self.value = nn.Linear(d, d)
            self.temporal = nn.MultiheadAttention(d, 4, batch_first=True)
            self.behavior = nn.Sequential(nn.Linear(behavior, d), nn.ReLU(), nn.Linear(d, d))
            self.head = nn.Sequential(nn.Linear(d * 2, d), nn.ReLU(), nn.Linear(d, 2))
            self.behavior_only = False

        def forward(self, eeg, valid, b):
            h = self.node(eeg)
            scores = self.query(h) @ self.key(h).transpose(-1, -2) / np.sqrt(h.shape[-1])
            h = (scores.softmax(-1) @ self.value(h)).mean(dim=-2)
            time = torch.arange(h.shape[1], device=h.device)
            h = h + torch.sin(time[None, :, None] / 10000 ** (torch.arange(h.shape[-1], device=h.device)[None, None, :] / h.shape[-1]))
            # Query at the current window; attend only to observed past/current windows.
            q = h[:, -1:, :]
            context, _ = self.temporal(q, h, h, key_padding_mask=~valid)
            z = torch.zeros_like(context[:, 0]) if self.behavior_only else context[:, 0]
            return self.head(torch.cat([z, self.behavior(b)], dim=-1))

    return GraphResidual()


def fit_neural(seq, mask, beh, target, base, valid_seq, valid_mask, valid_beh,
               valid_target, valid_base, *, behavior_only=False, epochs=100, seed=2026, device="auto"):
    import torch
    torch.manual_seed(seed)
    resolved = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    device = torch.device(resolved)
    model = network(seq.shape[2], seq.shape[3], beh.shape[1], seq.shape[1])
    model.behavior_only = behavior_only
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    def tensors(s, m, b, y, p):
        return (torch.tensor(s), torch.tensor(m), torch.tensor(b),
                torch.tensor(y, dtype=torch.float32), torch.tensor(p, dtype=torch.float32))
    train = tensors(seq, mask, beh, target, base)
    val = tensors(valid_seq, valid_mask, valid_beh, valid_target, valid_base)
    best, patience, state = np.inf, 0, None
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for ids in np.array_split(rng.permutation(len(target)), max(1, int(np.ceil(len(target)/64)))):
            s, m, b, y, p = (t[ids].to(device) for t in train)
            mu, logvar = model(s, m, b).unbind(-1)
            logvar = logvar.clamp(-6, 3)
            loss = .5 * (((y - p - mu) ** 2) * torch.exp(-logvar) + logvar).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        model.eval()
        with torch.no_grad():
            total, count = 0., 0
            for ids in np.array_split(np.arange(len(valid_target)), max(1, int(np.ceil(len(valid_target) / 256)))):
                mu = model(*(t[ids].to(device) for t in val[:3]))[:, 0]
                err = val[3][ids].to(device) - val[4][ids].to(device) - mu
                total += float(torch.sum(err.square()).item())
                count += len(ids)
            score = total / count
        if score < best - 1e-5:
            best, patience = score, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 15:
                break
    model.load_state_dict(state)
    return model


def evaluate(meta, seq, mask, beh, output: Path, holdout="R9", seed=2026, epochs=100, device="auto"):
    import torch
    output.mkdir(parents=True, exist_ok=True)
    for name in ("locked_predictions.csv", "metrics.json"):
        if (output / name).exists():
            raise FileExistsError(f"Locked evaluation already exists: {output / name}")
    release = meta.release.astype(str).str.upper().to_numpy()
    unexpected = set(release) - {"R4", "R5", "R7", holdout.upper()}
    if unexpected or holdout.upper() in {"R4", "R5", "R7"}:
        raise ValueError(f"Unexpected or overlapping release configuration: {sorted(unexpected)}")
    development = np.isin(release, ["R4", "R5", "R7"])
    test = release == holdout.upper()
    if not test.any() or not development.any():
        raise ValueError("Expected development R4/R5/R7 and a nonempty locked holdout")
    if set(meta.subject[development]) & set(meta.subject[test]):
        raise ValueError("Subject overlap between development and holdout")
    if meta.duplicated(["subject", "run", "onset"]).any():
        raise ValueError("Cross-release duplicate trial keys: deduplicate before evaluation")
    if meta.duplicated(["release", "subject", "run", "onset"]).any():
        raise ValueError("Repeated event keys")
    y = np.log(meta.rt.to_numpy(float))
    if not np.isfinite(y).all() or (meta.rt <= 0).any():
        raise ValueError("RT must be finite and positive")
    dev_idx = np.flatnonzero(development)
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
    fit_rel, val_rel = next(split.split(dev_idx, groups=meta.subject.iloc[dev_idx]))
    fit_idx, val_idx, test_idx = dev_idx[fit_rel], dev_idx[val_rel], np.flatnonzero(test)
    if min(len(fit_idx), len(val_idx), len(test_idx)) < 1:
        raise ValueError("Empty development, validation, or test partition")
    fitted, bscaler, bmodel = crossfit_behavior(beh[fit_idx], y[fit_idx], meta.subject.iloc[fit_idx].to_numpy())
    base_val = bmodel.predict(bscaler.transform(beh[val_idx]))
    base_test = bmodel.predict(bscaler.transform(beh[test_idx]))
    boosted = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15,
                                             l2_regularization=10., random_state=seed)
    boosted.fit(beh[fit_idx], y[fit_idx])
    boosted_test = boosted.predict(beh[test_idx])
    escaler = StandardScaler().fit(seq[fit_idx][mask[fit_idx]].reshape(-1, seq.shape[-1]))
    def scale_s(ids):
        z = escaler.transform(seq[ids].reshape(-1, seq.shape[-1])).reshape(seq[ids].shape)
        return np.where(mask[ids, :, None, None], z, 0).astype(np.float32)
    bs = StandardScaler().fit(beh[fit_idx])
    models = {}
    for key, only in (("behavior_neural", True), ("eeg_current", False), ("eeg_history", False)):
        def eeg_input(ids):
            s, v = scale_s(ids), mask[ids].copy()
            if key == "eeg_current":
                s[:, :-1] = 0.
                v[:, :-1] = False
            return s, v
        train_s, train_v = eeg_input(fit_idx)
        val_s, val_v = eeg_input(val_idx)
        test_s, test_v = eeg_input(test_idx)
        model = fit_neural(train_s, train_v, bs.transform(beh[fit_idx]).astype(np.float32),
            y[fit_idx], fitted, val_s, val_v,
            bs.transform(beh[val_idx]).astype(np.float32), y[val_idx], base_val,
            behavior_only=only, seed=seed, epochs=epochs, device=device)
        model.eval()
        model_device = next(model.parameters()).device
        means, variances = [], []
        scaled_beh = bs.transform(beh[test_idx]).astype(np.float32)
        with torch.no_grad():
            for ids in np.array_split(np.arange(len(test_idx)), max(1, int(np.ceil(len(test_idx) / 256)))):
                result = model(torch.as_tensor(test_s[ids], device=model_device),
                    torch.as_tensor(test_v[ids], device=model_device),
                    torch.as_tensor(scaled_beh[ids], device=model_device))
                means.append(result[:, 0].cpu().numpy())
                variances.append(result[:, 1].clamp(-6, 3).cpu().numpy())
        models[key] = (base_test + np.concatenate(means), np.concatenate(variances))
    truth = y[test_idx]
    out = meta.iloc[test_idx][["subject", "release", "run", "onset", "rt"]].copy()
    out["observed_log_rt"] = truth
    reference = beh[test_idx, 0].astype(float).copy()
    reference[beh[test_idx, 5] == 0] = float(np.median(y[fit_idx]))
    out["rolling_median_log_rt"] = reference
    out["observed_deviation_log_rt"] = truth - reference
    out["ridge_log_rt"] = base_test
    out["boosted_log_rt"] = boosted_test
    for key, (pred, lv) in models.items():
        out[key + "_log_rt"] = pred
        out[key + "_log_variance"] = lv
    for key in ("rolling_median", "ridge", "boosted", "behavior_neural", "eeg_current", "eeg_history"):
        out[key + "_deviation_log_rt"] = out[key + "_log_rt"] - reference
    out.to_csv(output / "locked_predictions.csv", index=False)
    metrics = {"n_trials": len(test_idx), "n_subjects": meta.subject.iloc[test_idx].nunique(),
               "validation_subjects": meta.subject.iloc[val_idx].nunique(), "seed": seed}
    for key in ("rolling_median", "ridge", "boosted", "behavior_neural", "eeg_current", "eeg_history"):
        pred = out[key + "_log_rt"].to_numpy()
        errors = truth - pred
        subject_mae = pd.DataFrame({"subject": out.subject.to_numpy(), "ae": np.abs(errors)}).groupby("subject").ae.mean()
        metrics[key] = {"mae_log_rt": float(np.mean(np.abs(errors))),
                        "rmse_log_rt": float(np.sqrt(np.mean(errors**2))),
                        "participant_macro_mae_log_rt": float(subject_mae.mean())}
    # Resample participants, not individual trials, to respect within-person dependence.
    subjects = out.subject.astype(str).unique()
    if len(subjects) >= 2:
        rng = np.random.default_rng(seed)
        grouped = {subject: out.loc[out.subject.astype(str).eq(subject)] for subject in subjects}
        contrasts = {}
        for competitor in ("behavior_neural", "eeg_current"):
            differences = []
            for _ in range(2000):
                drawn = rng.choice(subjects, size=len(subjects), replace=True)
                sampled = pd.concat([grouped[s] for s in drawn], ignore_index=True)
                a = np.abs(sampled.observed_log_rt - sampled.eeg_history_log_rt).mean()
                b = np.abs(sampled.observed_log_rt - sampled[competitor + "_log_rt"]).mean()
                differences.append(float(a - b))
            contrasts["eeg_history_minus_" + competitor + "_mae"] = {
                "point": metrics["eeg_history"]["mae_log_rt"] - metrics[competitor]["mae_log_rt"],
                "bootstrap_95_percentile": np.quantile(differences, [.025, .975]).tolist(),
                "resamples": 2000,
            }
        metrics["paired_participant_bootstrap"] = contrasts
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--channels", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--duration", type=float, default=2.)
    prep.add_argument("--flicker-hz", type=float, nargs=2, default=None,
                      metavar=("F1", "F2"))
    run = sub.add_parser("train")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--holdout", default="R9")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.manifest, args.output, args.channels, args.duration,
                tuple(args.flicker_hz) if args.flicker_hz else None)
    else:
        m = pd.read_csv(args.data / "trials.csv", dtype={"subject": str, "release": str, "run": str})
        m, s, v, b = sequences(m, np.load(args.data / "features.npy"))
        evaluate(m, s, v, b, args.output, args.holdout)
        digests = {}
        for name in ("trials.csv", "features.npy", "feature_schema.json"):
            path = args.data / name
            if path.exists():
                sha = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        sha.update(block)
                digests[name] = sha.hexdigest()
        (args.output / "input_hashes.json").write_text(json.dumps(digests, indent=2))


if __name__ == "__main__":
    main()
