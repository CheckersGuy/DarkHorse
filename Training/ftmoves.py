"""From-to move encoding (32 x 32 = 1024 policy outputs) and capture positions for the NNUE policy net.

The quiet-move data (POL1) encodes a move as e = 4 * from + direction (128 codes, Move::get_move_encoding);
captures (multi-jumps) do not fit into that scheme. A from-to policy has one output per (from, to) pair,
index 32 * from + to (bit squares, side to move = white, as the 128 codes; a position with Black to move is
mirrored, s -> 31 - s). Every quiet move has exactly one pair, so the 1B quiet labels map over one-to-one;
a capture gets its start and landing square (two paths with the same pair share one entry, see
scripts/capture_data.py).

FtPolicyLoader wraps a quiet-position loader (ThreadedBatchLoader, kind policy): it widens the 128-code
labels to 1024 and appends capture positions (CAP1 file, sampled at random) to every batch.
CaptureValLoader yields the CAP1 validation file once, in the same batch format.
"""
import os
import queue
import sys
import threading

import numpy as np
import torch

import Experimental as E

_L3, _L5, _R3, _R5 = 14737632, 117901063, 117901056, 3772834016
N_FT = 1024


def _enc_to_ft(e):
    f, d = divmod(e, 4)
    m = 1 << f
    t = {0: ((m & _L3) << 3) | ((m & _L5) << 5), 1: m << 4, 2: m >> 4, 3: ((m & _R3) >> 3) | ((m & _R5) >> 5)}[d]
    t &= 0xFFFFFFFF
    return 32 * f + t.bit_length() - 1 if t else -1


ENC2FT = torch.tensor([_enc_to_ft(e) for e in range(128)], dtype=torch.long)
ENC_VALID = ENC2FT >= 0
assert len(set(ENC2FT[ENC_VALID].tolist())) == int(ENC_VALID.sum()), "the quiet table must be one-to-one"
_cache = {}


def enc_to_ft(t, fill):
    """[B, 128] per-code values -> [B, 1024] per from-to pair (codes without a move dropped, rest = fill)"""
    key = t.device
    if key not in _cache:
        _cache[key] = (ENC2FT[ENC_VALID].to(t.device), ENC_VALID.nonzero().flatten().to(t.device))
    dst, src = _cache[key]
    out = torch.full((t.shape[0], N_FT), fill, dtype=t.dtype, device=t.device)
    out[:, dst] = t[:, src]
    return out


def _capture_data():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
    import capture_data as CD   # noqa: E402
    return CD


class CaptureRows:
    """CAP1 file (memory-mapped) -> batches (root value [B], bitboards [B*3] white to move, scores [B, 1024],
    mask [B, 1024]) on the CPU; random batches from a background thread (prefetch) or a pass in file order"""

    def __init__(self, path, seed=1):
        CD = _capture_data()
        self.d = CD.open_cap1(path)
        self.maxc = CD.MAXC
        self.n_pos = len(self.d)
        self.gen = torch.Generator().manual_seed(seed)
        self.q = self.stop = self.thread = None

    def cpu_batch(self, sel, pin=False):
        sel = np.sort(np.asarray(sel))
        r = np.array(self.d[sel])
        B = len(sel)
        n = torch.from_numpy(r["n"].astype(np.int64))
        valid = torch.arange(self.maxc)[None, :] < n[:, None]
        c = r["c"]
        idx = torch.from_numpy(c["frm"].astype(np.int64) * 32 + c["to"].astype(np.int64))
        score = torch.from_numpy(c["score"].astype(np.float32))
        rows = torch.arange(B)[:, None].expand_as(idx)
        q = torch.zeros(B, N_FT)
        m = torch.zeros(B, N_FT, dtype=torch.bool)
        q[rows[valid], idx[valid]] = score[valid]
        m[rows[valid], idx[valid]] = True
        pos = torch.from_numpy(np.stack([r["wp"], r["bp"], r["k"]], axis=1).astype(np.int64).reshape(-1))
        out = (torch.from_numpy(r["root"].astype(np.float32)), pos, q, m)
        return tuple(t.pin_memory() for t in out) if pin else out

    def start(self, B, depth=4, pin=True, window=True):
        """background thread: the next random batches of B rows, in the generator's order. window (default): each
        batch = B consecutive rows from a random offset; the CAP1 file is shuffled (capture_data.py), so that is a
        random sample too, read in one go (B rows scattered over the 3.8 GB file made the memory-mapped reads, with
        the kernel's read-ahead, ~170 MB/s of disk traffic and cut the training to 1/6 of its speed, 2026-12-19);
        window=False: B rows drawn independently"""
        self.B, self.q, self.stop = B, queue.Queue(maxsize=depth), threading.Event()

        def work():
            try:
                while not self.stop.is_set():
                    if window and self.n_pos >= B:   # (a file smaller than a batch: independent rows)
                        o = int(torch.randint(0, self.n_pos - B + 1, (1,), generator=self.gen))
                        sel = np.arange(o, o + B)
                    else:
                        sel = torch.randint(0, self.n_pos, (B,), generator=self.gen).numpy()
                    b = self.cpu_batch(sel, pin=pin)
                    while not self.stop.is_set():
                        try:
                            self.q.put(b, timeout=0.2)
                            break
                        except queue.Full:
                            pass
            except BaseException as e:   # hand the error to next() (else the consumer would wait for ever)
                self.q.put(e)
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def next(self):
        b = self.q.get()
        if isinstance(b, BaseException):
            raise RuntimeError("capture loader thread failed") from b
        return b

    def close(self):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            self.thread = None


def capture_tensors(b, dev, num_buckets):
    """CPU batch of CaptureRows -> the loader's tuple (evals [n,1], buckets [n,1], inputs [n,120], q, m)"""
    root, pos, q, m = (t.to(dev, non_blocking=True) for t in b)
    n = root.shape[0]
    x = E.expand_inputs(pos, n)
    bk = E.bucket_ids(pos, n, num_buckets)
    return root.view(n, 1), bk.view(n, 1), x, q, m


class FtPolicyLoader:
    """quiet batches widened to 1024 outputs, plus n_cap capture rows per batch (a random window of the shuffled
    capture file, see CaptureRows.start)"""

    def __init__(self, base, captures=None, n_cap=0, num_buckets=128, device="cuda", seed=1):
        self.base, self.n_cap, self.num_buckets, self.dev = base, n_cap, num_buckets, device
        self.caps = CaptureRows(captures, seed) if captures and n_cap else None
        if self.caps:
            self.caps.start(n_cap, pin=device != "cpu")

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        for ev, bk, x, q, m in self.base:
            q, m = enc_to_ft(q, 0.0), enc_to_ft(m, False)
            if self.caps:
                cev, cbk, cx, cq, cm = capture_tensors(self.caps.next(), x.device, self.num_buckets)
                ev, bk, x = torch.cat([ev, cev]), torch.cat([bk, cbk]), torch.cat([x, cx])
                q, m = torch.cat([q, cq]), torch.cat([m, cm])
            yield ev, bk, x, q, m

    def close(self):
        if self.caps:
            self.caps.close()
        if hasattr(self.base, "close"):
            self.base.close()


class CaptureValLoader:
    """the CAP1 validation file once, in file order, batches of B rows (last one smaller)"""

    def __init__(self, path, B, num_buckets=128, device="cuda"):
        self.caps, self.B, self.num_buckets, self.dev = CaptureRows(path), B, num_buckets, device

    def __len__(self):
        return (self.caps.n_pos + self.B - 1) // self.B

    def __iter__(self):
        for s in range(0, self.caps.n_pos, self.B):
            yield capture_tensors(self.caps.cpu_batch(np.arange(s, min(s + self.B, self.caps.n_pos))), self.dev,
                                  self.num_buckets)
