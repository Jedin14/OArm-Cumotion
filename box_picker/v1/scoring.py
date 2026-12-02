"""A fine-tuned scoring part next to SAM 3.1's own: each outline gets the higher of the two scores.

SAM 3.1 decides how much each outline it found counts as the word asked for ("box") in a small part,
dot_prod_scoring (1.2 M of its 854 M parameters). box_picking/finetune/train_scores.py trains a copy of
it on a few of our pictures, so plain white boxes score high and steady (0.65-0.88 where SAM as it is
gave 0.37-0.80). Alone, the copy loses some views it never saw (a fallen box lying with its big printed
face to the camera, 23 Nov). So both run, on the same numbers from the rest of SAM, and each outline
keeps the higher score: what SAM as it is finds stays found; the copy only adds.

SAM loads once; the copy is a 4.7 MB file and runs in well under a millisecond. Since 23 Nov a file
can also carry a fine-tuned presence part (box_picking/finetune/train_presence.py): every box's score
is its own score x the presence score, and that takes the higher of the two as well.

    finder = BoxFinder("box", 0.4)
    add_tuned_scoring(finder, "box_picking/finetune/weights/<name>_scoring.pt")
"""
import copy

import torch


class HigherOf(torch.nn.Module):
    """SAM's scoring part and the fine-tuned copy, the higher of their two logits per outline."""

    def __init__(self, base, tuned):
        super().__init__()
        self.base, self.tuned = base, tuned

    def forward(self, hs, prompt, prompt_mask):
        return torch.maximum(self.base(hs, prompt, prompt_mask), self.tuned(hs, prompt, prompt_mask))


class HigherPresence(torch.nn.Module):
    """SAM's presence part ("is there a box in this picture?") and a fine-tuned copy: the higher logit.
    Stands in for the decoder's presence_token_head; its presence_token_out_norm becomes a pass-through
    (each side applies its own norm)."""

    def __init__(self, base_norm, base_head, norm, head):
        super().__init__()
        self.base_norm, self.base_head, self.norm, self.head = base_norm, base_head, norm, head

    def forward(self, x):
        return torch.maximum(self.base_head(self.base_norm(x)), self.head(self.norm(x)))


def add_tuned_scoring(finder, path):
    """Put the fine-tuned parts in `path` next to the finder's SAM's own (box_masks.BoxFinder, the
    robot's too). `path` holds either the box scoring alone (try3 and earlier: a state dict), or
    {"scoring": ..., "presence": {"norm": ..., "head": ...}} (train_presence.py). Calling it again
    replaces the copies, so an older file (the fallback) works by just pointing at it. -> the path."""
    model = finder.processor.model
    dev = next(model.parameters()).device
    data = torch.load(path, map_location=dev, weights_only=True)
    scoring = data.get("scoring", data) if isinstance(data, dict) else data
    base = model.dot_prod_scoring
    if isinstance(base, HigherOf):
        base = base.base
    tuned = copy.deepcopy(base)
    tuned.load_state_dict(scoring)
    tuned.eval()
    model.dot_prod_scoring = HigherOf(base, tuned)
    dec = model.transformer.decoder
    if isinstance(dec.presence_token_head, HigherPresence):    # back to SAM's own presence first
        dec.presence_token_out_norm, dec.presence_token_head = dec.presence_token_head.base_norm, dec.presence_token_head.base_head
    parts = "box scoring"
    if isinstance(data, dict) and "presence" in data:
        norm, head = copy.deepcopy(dec.presence_token_out_norm), copy.deepcopy(dec.presence_token_head)
        norm.load_state_dict(data["presence"]["norm"])
        head.load_state_dict(data["presence"]["head"])
        norm.eval(); head.eval()
        dec.presence_token_head = HigherPresence(dec.presence_token_out_norm, dec.presence_token_head, norm, head)
        dec.presence_token_out_norm = torch.nn.Identity()
        parts = "box scoring and presence"
    print(f"scoring: the higher of SAM 3.1's own and {path} ({parts})", flush=True)
    return path
