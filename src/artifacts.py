"""
Save fitted models to disk and load them back, so streaming never refits.

One file per model in outputs/artifacts/, plus manifest.json recording the
config fingerprint each file was made with. If config.py changes, the
fingerprint no longer matches and the model is refitted automatically.
"""

import json
import os

import joblib

import config

MANIFEST = os.path.join(config.ARTIFACT_DIR, "manifest.json")


def slug(name):
    return name.lower().replace(" ", "_").replace("-", "_")


def _read_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            return json.load(f)
    return {}


def _write_manifest(manifest):
    os.makedirs(config.ARTIFACT_DIR, exist_ok=True)
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)


def save_state(name, state, fingerprint):
    os.makedirs(config.ARTIFACT_DIR, exist_ok=True)
    if "net" in state:
        import torch
        payload = {k: v for k, v in state.items() if k != "net"}
        payload["state_dict"] = state["net"].state_dict()
        filename = slug(name) + ".pt"
        torch.save(payload, os.path.join(config.ARTIFACT_DIR, filename))
    else:
        filename = slug(name) + ".joblib"
        joblib.dump(state, os.path.join(config.ARTIFACT_DIR, filename))
    manifest = _read_manifest()
    manifest[slug(name)] = {"fingerprint": fingerprint, "file": filename}
    _write_manifest(manifest)
    return filename


def load_state(name, fingerprint):
    """Return the saved state, or None if there is no file or it was made
    with different settings."""
    entry = _read_manifest().get(slug(name))
    if entry is None or entry["fingerprint"] != fingerprint:
        return None
    path = os.path.join(config.ARTIFACT_DIR, entry["file"])
    if path.endswith(".pt"):
        import torch
        import nets
        payload = torch.load(path, weights_only=True)
        state_dict = payload.pop("state_dict")
        if payload["arch"] == "lstm":
            net = nets.make_lstm(payload["hidden_size"])
        else:
            net = nets.make_cnn()
        net.load_state_dict(state_dict)
        net.eval()
        payload["net"] = net
        return payload
    return joblib.load(path)


def artifact_bytes(name):
    entry = _read_manifest().get(slug(name))
    if entry is None:
        return float("nan")
    return float(os.path.getsize(os.path.join(config.ARTIFACT_DIR, entry["file"])))
