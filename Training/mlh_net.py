"""Moves-left (MLH) net on the current training pipeline: the engine's Network<128, 32, 32, 1, 128>,
quantisation-aware (engine integer arithmetic), compact loader, lean loop, cosine schedule.

Data: POL1 files whose value field holds the moves-left label (plies until the game ended),
made by scripts/mlh_to_pol1.py from the old 18-byte sample files.
Target: clamp(label, 0, 300) / 300; the engine reads the output as round(out / 127 * 300).
"""
import torch

import Experimental


class MLHNet(Experimental.ValueNetwork):
    LABEL_MAX = 300.0

    def __init__(self, run_name, l1=128, num_buckets=128):
        super().__init__(run_name, l1=l1, num_buckets=num_buckets)

    def _target(self, ev):
        return ev.clamp(0.0, self.LABEL_MAX) / self.LABEL_MAX

    def _train_loss(self, batch):
        out, ev, _ = self._logit(batch)
        return (out - self._target(ev)).pow(2).mean()

    def _shared_step(self, batch, stage):
        out, ev, x = self._logit(batch)
        n = ev.numel()
        target = self._target(ev)
        loss = (out - target).pow(2).mean()
        is_train = stage == "train"
        with torch.no_grad():
            plies = (out * self.LABEL_MAX).clamp(0.0, self.LABEL_MAX)
            lab = target * self.LABEL_MAX
            err = plies - lab
            stats = {"mae_plies": err.abs().mean(), "bias_plies": err.mean()}
            if not is_train:
                for name, lo, hi in (("le30", -1, 30), ("31_80", 30, 80), ("81_150", 80, 150), ("gt150", 150, 301)):
                    sel = (lab > lo) & (lab <= hi)
                    if sel.any():
                        stats[f"mae_{name}"] = err[sel].abs().mean()
        self.log(f"{stage}/loss", loss.detach(), on_step=is_train, on_epoch=not is_train,
                 prog_bar=True, batch_size=n)
        for k, v in stats.items():
            self.log(f"{stage}/{k}", v, on_step=is_train, on_epoch=not is_train, batch_size=n)
        return loss
