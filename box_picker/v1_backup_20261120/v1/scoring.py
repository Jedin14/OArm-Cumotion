"""A fine-tuned scoring part next to SAM 3.1's own: each outline gets the higher of the two scores.

SAM 3.1 decides how much each outline it found counts as the word asked for ("box") in a small part,
dot_prod_scoring (1.2 M of its 854 M parameters). box_picking/finetune/train_scores.py trains a copy of
it on a few of our pictures, so plain white boxes score high and steady (0.65-0.88 where SAM as it is
gave 0.37-0.80). Alone, the copy loses some views it never saw (a fallen box lying with its big printed
face to the camera, 23 Nov). So both run, on the same numbers from the rest of SAM, and each outline
keeps the higher score: what SAM as it is finds stays found; the copy only adds.

SAM loads once; the copy is a 4.7 MB file and runs in well under a millisecond.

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


def add_tuned_scoring(finder, path):
    """Put the fine-tuned scoring part in `path` next to the finder's SAM's own (box_masks.BoxFinder,
    the robot's too). Calling it again replaces the copy. -> the path."""
    model = finder.processor.model
    base = model.dot_prod_scoring
    if isinstance(base, HigherOf):
        base = base.base
    tuned = copy.deepcopy(base)
    p = next(base.parameters())
    tuned.load_state_dict(torch.load(path, map_location=p.device, weights_only=True))
    tuned.eval()
    model.dot_prod_scoring = HigherOf(base, tuned)
    print(f"scoring: the higher of SAM 3.1's own and {path}", flush=True)
    return path
