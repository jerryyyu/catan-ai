"""Offline #172 research adapter for joint_polished.score. No policy or serving registration."""

from copy import deepcopy
from hashlib import sha256
import io
import json

FIT = "0ddcbe7ea07ac750d4c79776bb6dc0c0ec28df7a4e50e59b995c4376005ab426"
PARENT = "d94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8"


class ValueOnly:
    """Keep the full tuned model for dense and menu value scoring."""

    def __init__(self, model):
        self._model = model
        self.encode = model.encode
        self.value = model.value

    def menu_logits(self, graph, history):
        from scripts.joint_value_reuse import menu_logits

        return menu_logits(self._model, graph, history)


def bind(parent, weights):
    import torch
    from torch.nn import functional as F

    layer = parent.global_attention
    if parent.training or layer.norm_first or layer.activation is not F.relu or layer.dropout.p or layer.dropout2.p:
        raise ValueError("expected eval post-norm ReLU parent")
    targets = {
        "tail.linear1": layer.linear1,
        "tail.linear2": layer.linear2,
        "tail.norm2": layer.norm2,
        "tuned": parent.value,
        "linear": parent.value,
    }
    expected = {f"{prefix}.{k}": v for prefix, module in targets.items() for k, v in module.state_dict().items()}
    if weights.keys() != expected.keys() or any(
        t.shape != expected[k].shape or t.dtype != torch.float32 or not torch.isfinite(t).all()
        for k, t in weights.items()
    ):
        raise ValueError("invalid selective checkpoint")
    # The policy may still own parent. Apply only the final token-wise FFN and readout to a private copy.
    model = deepcopy(parent).requires_grad_(False)
    changes = {
        k.replace("tail.", "global_attention.").replace("tuned.", "value."): t
        for k, t in weights.items()
        if not k.startswith("linear.")
    }
    model.load_state_dict({**model.state_dict(), **changes}, strict=True)
    return ValueOnly(model)


def load(folder):
    import torch
    from scripts import joint_polished as polished

    receipt = (folder / "DONE.json").read_bytes()
    if sha256(receipt).hexdigest() != FIT:
        raise ValueError("wrong selective fit")
    meta = json.loads(receipt)
    spec = json.loads(polished.full.SPEC.read_bytes())
    raw = (folder / "critics.pt").read_bytes()
    if (
        meta["parent"] != PARENT
        or spec["fit"] != dict(receipt=PARENT, checkpoint=meta["checkpoint"])
        or sha256(raw).hexdigest() != meta["critics"]
    ):
        raise ValueError("wrong parent or selective weights")
    parent = polished.field.load("runs/u500", polished.full.SPEC)
    return bind(parent, torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
