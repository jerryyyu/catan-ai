"""Research-only #307 inference. Never change the legacy checkpoint convention."""

import hashlib
import io
import json
from pathlib import Path

import torch

from scripts import joint_dense as dense

PRODUCER = "259794bb3e047ced47382418e21f05eb4fc3cd3f"


def _read(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed dense artifact {path.name}")
    return raw


class _DenseProjection(torch.nn.Linear):
    """Both JointModel.encode and joint_query.selected_tokens enter here."""

    def forward(self, graph):
        # Own the buffer. Callers can share raw inputs with a legacy comparator.
        canonical = graph.clone()
        root = canonical[:, dense.GLOBAL]
        setup = root[:, dense.SETUP].ne(0).any(dim=1)
        root[:, 11].masked_fill_(~setup, 0)
        return super().forward(canonical)


def load_dense(folder, receipt_sha256):
    """Load an independently pinned, finished fit for offline diagnostics only.

    A completed negative experiment is also inspectable. This is not a strength
    gate. Keep using this loader after copying artifacts, since a state dict
    alone does not identify the input convention.
    """
    folder = Path(folder)
    receipt = json.loads(_read(folder / "DONE.json", receipt_sha256))
    coverage = receipt["coverage"]
    totals = tuple(sum(v[k] for v in coverage.values()) for k in ("games", "rows", "policy"))
    if (
        receipt["revision"] != dict(head=PRODUCER, dirty=False)
        or receipt["parent"] != dense.PARENT
        or receipt["config"] != dense.CONFIG
        or receipt["backend"] != "cython"
        or receipt["device"] != "mps"
        or set(coverage) != {"t10", "t13", "t14", "public", "milestone", "greedy"}
        or totals != dense.EXPECTED
        or receipt["steps"] != (totals[1] + dense.CONFIG["batch"] - 1) // dense.CONFIG["batch"]
    ):
        raise ValueError("unexpected dense fit")
    _read(folder / "dev.json", receipt["dev_sha256"])
    raw = _read(folder / "epoch-1.pt", receipt["checkpoint"])
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    if saved["schema"] != "joint-172-v1" or saved["width"] != 64:
        raise ValueError("unexpected dense model")
    with torch.random.fork_rng(devices=[]):
        model = dense.JointModel(dense.board_layout(), width=saved["width"])
        model.project = _DenseProjection(model.project.in_features, model.project.out_features)
    model.load_state_dict(saved["state_dict"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite dense weights")
    return model.eval().requires_grad_(False)
