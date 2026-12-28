"""Lean training loop for the policy net (replaces pytorch_lightning.Trainer.fit).

Lightning costs several ms of Python per step (hooks, closures, progress and result
bookkeeping) plus a host sync per step (loss .item()), which dominates the ~7 ms GPU
step of this small net. This loop keeps exactly the same TensorBoard metrics by
reusing the model's own code (training_step, _shared_step, on_before_optimizer_step,
_log_weight_stats) and replacing model.log with a collector:

  train/*, train/grad_norm, epoch  every log_every steps (step = batch index, i.e.
                                    49, 99, ... like Lightning)
  val/*, val_by/*                   once per epoch at step global_step-1, batch-size
                                    weighted means (Lightning's on_epoch reduction)
  weights/* scalars + histograms    once per epoch

Checkpoints use Lightning's keys (state_dict, optimizer_states, lr_schedulers, epoch,
global_step), so --resume also works from checkpoints written by the Lightning loop.
"""
import glob
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter


class _MetricCollector:
    """Stands in for LightningModule.log."""

    def __init__(self, writer):
        self.writer = writer
        self.mode = None          # "train", "val" or "epoch"
        self.pending = []         # (name, tensor/float) of the current logging step
        self.acc = {}             # val: name -> (weighted sum, weight)
        self.loss_sum = 0.0       # train/loss of the logging steps since the last progress line
        self.loss_n = 0
        self.epoch_loss_sum = 0.0  # train/loss of the logging steps of the current epoch
        self.epoch_loss_n = 0

    rename = None   # e.g. ("val", "val_ema"): validation of the averaged weights under another name

    def __call__(self, name, value, on_step=None, on_epoch=None, prog_bar=False,
                 batch_size=None, **kwargs):
        if self.rename and name.split("/")[0] in ("val", "val_by"):
            name = name.replace(self.rename[0], self.rename[1], 1)
        if self.mode == "val":
            w = float(batch_size) if batch_size is not None else 1.0
            v = value.detach().float() if torch.is_tensor(value) else float(value)
            s, n = self.acc.get(name, (0.0, 0.0))
            self.acc[name] = (s + v * w, n + w)
        elif self.mode in ("train", "epoch"):
            self.pending.append((name, value))
        # mode None: not a logging step -> ignored

    def flush(self, step):
        if self.pending:
            vals = [v.detach().float() if torch.is_tensor(v) else torch.tensor(float(v))
                    for _, v in self.pending]
            floats = torch.stack([v.cpu() for v in vals]).tolist()   # one sync
            for (name, _), f in zip(self.pending, floats):
                self.writer.add_scalar(name, f, step)
                if name == "train/loss":
                    self.loss_sum += f
                    self.loss_n += 1
                    self.epoch_loss_sum += f
                    self.epoch_loss_n += 1
        self.pending = []

    def flush_val(self, step):
        for name, (s, n) in self.acc.items():
            self.writer.add_scalar(name, float(s / n) if n else 0.0, step)
        self.acc = {}


def _next_version(log_root):
    versions = [int(p.rsplit("_", 1)[1]) for p in glob.glob(os.path.join(log_root, "version_*"))
                if p.rsplit("_", 1)[1].isdigit()]
    return max(versions) + 1 if versions else 0


_stop_requested = False


def _on_sigterm(signum, frame):
    """stop / pause from the control page (SIGTERM): finish the current step, save a
    mid-epoch checkpoint (last.ckpt with "batch") and exit; resume continues there"""
    global _stop_requested
    _stop_requested = True


class _WeightAverages:
    """Averaged copies of the weights (--avg): EMA over every step (half-life ema_half steps)
    and SWA = equal-weight mean of the weights every swa_every steps from swa_start (a fraction
    of all steps). Validated and exported next to the normal weights at every epoch end."""

    def __init__(self, model, total_steps, ema_half=5000, swa_start=0.67, swa_every=50):
        self.params = [p for p in model.parameters()]
        self.ema = [p.detach().clone() for p in self.params]
        self.swa = [p.detach().clone() for p in self.params]
        self.decay = 0.5 ** (1.0 / ema_half)
        self.swa_from = int(total_steps * swa_start)
        self.swa_every = swa_every
        self.swa_n = 0

    @torch.no_grad()
    def update(self, step):
        cur = [p.detach() for p in self.params]
        torch._foreach_lerp_(self.ema, cur, 1.0 - self.decay)
        if step >= self.swa_from and step % self.swa_every == 0:
            self.swa_n += 1
            torch._foreach_lerp_(self.swa, cur, 1.0 / self.swa_n)   # running mean

    def state(self):
        return {"ema": self.ema, "swa": self.swa, "swa_n": self.swa_n}

    def load(self, st):
        for d, s in zip(self.ema, st["ema"]):
            d.copy_(s)
        for d, s in zip(self.swa, st["swa"]):
            d.copy_(s)
        self.swa_n = st["swa_n"]

    @torch.no_grad()
    def swap(self, which):
        """exchange the model's weights with the average `which` (call again to swap back)"""
        avg = self.ema if which == "ema" else self.swa
        for p, a in zip(self.params, avg):
            tmp = p.detach().clone()
            p.copy_(a)
            a.copy_(tmp)


def fit(model, train_loader, val_loader, run, max_epochs, ckpt_dir, resume=False,
        log_every=50, precision="tf32", print_every=2000, limit_train_batches=None,
        limit_val_batches=None, avg=False, avg_opts=None, extra_val=()):
    """extra_val: [(suffix, loader)] further validation sets, logged as val<suffix>/* (e.g. "_cap" ->
    val_cap/*, and val_ema_cap/* for the averaged weights)"""
    dev = torch.device("cuda")
    model.to(dev)
    optimizers, schedulers = model.configure_optimizers()
    opt, sched = optimizers[0], schedulers[0]
    interval = "epoch"
    if isinstance(sched, dict):                   # {"scheduler": ..., "interval": "step"}
        interval = sched.get("interval", "epoch")
        sched = sched["scheduler"]

    start_epoch, global_step, skip = 0, 0, 0
    os.makedirs(ckpt_dir, exist_ok=True)
    last = os.path.join(ckpt_dir, "last.ckpt")
    if resume:
        if not os.path.exists(last):
            raise SystemExit(f"resume: no checkpoint {last} (the run was stopped before its first "
                             f"checkpoint)")
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer_states"][0])
        sched.load_state_dict(ck["lr_schedulers"][0])
        global_step = ck["global_step"]
        if ck.get("batch"):   # paused inside an epoch: continue that epoch after the saved batch
            start_epoch, skip = ck["epoch"], ck["batch"]
            ds = getattr(train_loader, "ds", None)
            if ck.get("data_pos") and hasattr(ds, "resume_at"):
                ds.resume_at(ck["data_pos"])
                print(f"training file: continuing at record {ck['data_pos'][0]:,}", flush=True)
        else:
            start_epoch = ck["epoch"] + 1
        print(f"resumed from {last}: epoch {start_epoch}" + (f" after batch {skip}" if skip else "")
              + f", global step {global_step}", flush=True)
    import signal
    signal.signal(signal.SIGTERM, _on_sigterm)

    log_root = os.path.join("lightning_logs", run)
    writer = SummaryWriter(os.path.join(log_root, f"version_{_next_version(log_root)}"))
    log = _MetricCollector(writer)
    model.log = log                 # instance attribute shadows LightningModule.log
    model._lean = True
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16"
                else torch.autocast("cuda", enabled=False))

    n_train = len(train_loader) if limit_train_batches is None else min(len(train_loader), limit_train_batches)
    averages = _WeightAverages(model, max_epochs * n_train, **(avg_opts or {})) if avg else None
    if averages and resume and "averages" in ck:
        averages.load(ck["averages"])
    for epoch in range(start_epoch, max_epochs):
        # iter() per epoch like Lightning: ThreadedBatchLoader yields len() batches per
        # iter() and keeps its thread/stream across epochs (prefetched batches carry over)
        train_iter = iter(train_loader)
        model.train()
        first = skip if epoch == start_epoch else 0
        t0, t_last, s_last = time.time(), time.time(), first
        for i in range(first, n_train):
            batch = next(train_iter)
            # new step for CUDA graph trees (no-op with --no-cudagraphs)
            torch.compiler.cudagraph_mark_step_begin()
            logging_step = (global_step + 1) % log_every == 0
            model._lean_log_now = logging_step
            log.mode = "train" if logging_step else None
            with autocast:
                loss = model.training_step(batch, i)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            model.on_before_optimizer_step(opt)        # grad norm on logging steps
            opt.step()
            if averages:
                averages.update(global_step)
            if interval == "step":
                sched.step()
            if logging_step:
                log.pending.append(("train/lr", float(opt.param_groups[0]["lr"])))
                log.pending.append(("epoch", float(epoch)))
                log.flush(global_step)
            global_step += 1
            if _stop_requested:   # pause: checkpoint after this batch, then exit
                ck = {"epoch": epoch, "batch": i + 1, "global_step": global_step,
                      "state_dict": model.state_dict(), "optimizer_states": [opt.state_dict()],
                      "lr_schedulers": [sched.state_dict()], "hyper_parameters": dict(model.hparams),
                      "loop": "lean"}
                if averages:
                    ck["averages"] = averages.state()
                if getattr(train_loader, "data_pos", None):   # where the training file has been read up to
                    ck["data_pos"] = train_loader.data_pos
                torch.save(ck, last + ".tmp")
                os.replace(last + ".tmp", last)
                writer.flush()
                writer.close()
                print(f"paused: checkpoint after epoch {epoch} batch {i + 1}/{n_train} "
                      f"(global step {global_step}) in {last}", flush=True)
                for loader in (train_loader, val_loader, *(ld for _, ld in extra_val)):
                    if hasattr(loader, "close"):
                        loader.close()
                return
            if (i + 1) % print_every == 0:
                torch.cuda.synchronize()
                now = time.time()
                # mean training loss of the logging steps since the last line (control page chart)
                tl = f"  loss {log.loss_sum / log.loss_n:.6g}" if log.loss_n else ""
                log.loss_sum, log.loss_n = 0.0, 0
                print(f"epoch {epoch} step {i + 1}/{n_train}  {(i + 1 - s_last) / (now - t_last):.1f} it/s{tl}",
                      flush=True)
                t_last, s_last = now, i + 1
        torch.cuda.synchronize()
        train_time = time.time() - t0

        # ---- validation (same metrics as Lightning's on_epoch logging)
        model.eval()
        model._lean_log_now = False
        log.mode = "val"
        n_val = 0
        with torch.no_grad(), autocast:
            for j, vb in enumerate(val_loader):
                if limit_val_batches is not None and j >= limit_val_batches:
                    break
                model.validation_step(vb, j)
                n_val += 1
        val_loss = log.acc.get("val/loss", (0.0, 1.0))
        hlm = log.acc.get("val/hl_mse")
        act = [log.acc.get(f"val/active_{k}") for k in ("blocks", "neurons")]   # value net only
        # mean training loss of the epoch (logging steps), stored next to the validation metrics
        train_epoch = log.epoch_loss_sum / log.epoch_loss_n if log.epoch_loss_n else float("nan")
        log.epoch_loss_sum, log.epoch_loss_n = 0.0, 0
        if log.acc and train_epoch == train_epoch:
            log.acc["val/train_loss"] = (train_epoch, 1.0)
        log.flush_val(global_step - 1)
        extra_losses = {}

        def run_extra(prefix):
            for suffix, loader in extra_val:
                log.rename, log.mode = ("val", f"{prefix}{suffix}"), "val"
                with torch.no_grad(), autocast:
                    for j, vb in enumerate(loader):
                        model.validation_step(vb, j)
                a = log.acc.get(f"{prefix}{suffix}/loss", (0.0, 1.0))
                extra_losses[f"{prefix}{suffix}"] = float(a[0] / a[1]) if a[1] else float("nan")
                log.flush_val(global_step - 1)
                log.rename, log.mode = None, None
        run_extra("val")

        # ---- epoch end: weight statistics, LR step, .quant export, checkpoint
        log.mode = "epoch"
        model._log_weight_stats()                       # weights/*_saturated, *_delta_ratio
        hidden = [("l2", model.layer_sec)] if hasattr(model, "layer_sec") else \
            [(f"res{i}", l) for i, l in enumerate(model.res_layers)]   # residual value net
        for name, layer in [("l1", model.layer_one), *hidden, ("out", model.output)]:
            writer.add_histogram(f"weights/{name}", layer.weight.detach().float().cpu(), epoch)
        log.pending.append(("epoch", float(epoch)))
        log.flush(global_step - 1)
        log.mode = None
        if interval == "epoch":
            sched.step()
        model.save_quantized_bucket(f"{model.run_name}_{epoch}.quant")
        model.to(dev)
        avg_losses = {}
        if averages:
            # validate + export the averaged weights: val_ema/*, val_swa/* and <run>-ema_<epoch>.quant,
            # <run>-swa_<epoch>.quant (SWA only once it has samples)
            for which in ("ema", "swa"):
                if which == "swa" and averages.swa_n == 0:
                    continue
                averages.swap(which)
                log.rename = ("val", f"val_{which}")
                log.mode = "val"
                with torch.no_grad(), autocast:
                    for j, vb in enumerate(val_loader):
                        if limit_val_batches is not None and j >= limit_val_batches:
                            break
                        model.validation_step(vb, j)
                a = log.acc.get(f"val_{which}/loss", (0.0, 1.0))
                avg_losses[which] = float(a[0] / a[1]) if a[1] else float("nan")
                log.flush_val(global_step - 1)
                log.rename, log.mode = None, None
                run_extra(f"val_{which}")
                model.save_quantized_bucket(f"{model.run_name}-{which}_{epoch}.quant")
                model.to(dev)
                averages.swap(which)
            model.train()
        ck = {"epoch": epoch, "global_step": global_step, "state_dict": model.state_dict(),
              "optimizer_states": [opt.state_dict()], "lr_schedulers": [sched.state_dict()],
              "hyper_parameters": dict(model.hparams), "loop": "lean"}
        if averages:
            ck["averages"] = averages.state()
        torch.save(ck, os.path.join(ckpt_dir, f"epoch={epoch}.ckpt"))
        torch.save(ck, last)
        writer.flush()
        vl = float(val_loss[0] / val_loss[1]) if val_loss[1] else float("nan")
        print(f"epoch {epoch} done: {n_train} batches in {train_time:.0f} s "
              f"({(n_train - first) / train_time:.1f} it/s), {n_val} val batches, val/loss {vl:.4f}"
              + (f", train/loss {train_epoch:.6f}" if train_epoch == train_epoch else "")
              + "".join(f", {k} {v:.6f}" for k, v in avg_losses.items())
              + "".join(f", {k}/loss {v:.6f}" for k, v in extra_losses.items())
              + (f", active blocks {float(act[0][0] / act[0][1]):.1f} of {model.l1 // 4}, "
                 f"active neurons {float(act[1][0] / act[1][1]):.1f}" if all(act) else "")
              + (f", categorical head {float(hlm[0] / hlm[1]):.6f}" if hlm else ""), flush=True)
    writer.close()
    for loader in (train_loader, val_loader, *(ld for _, ld in extra_val)):     # clean thread shutdown (see close())
        if hasattr(loader, "close"):
            loader.close()
