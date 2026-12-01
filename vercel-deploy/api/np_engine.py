"""NumPy-only inference for the trained CNN-BiLSTM-CTC checkpoint.

Same network and weights as model/model.py (read from the TensorFlow checkpoint,
exported once to model/weights.npz), executed without TensorFlow so the API fits
in a small free-tier container.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KERNELS = [5, 5, 3, 3, 3]
POOLS = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 2)]
BN_EPS = 1e-3


def _conv_same(x, k):
    # x: (B,H,W,Cin), k: (kh,kw,Cin,Cout)
    kh, kw, cin, cout = k.shape
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    xp = np.pad(x, ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw), (0, 0)))
    win = sliding_window_view(xp, (kh, kw), axis=(1, 2))  # B,H,W,Cin,kh,kw
    win = win.transpose(0, 1, 2, 4, 5, 3).reshape(x.shape[0], x.shape[1], x.shape[2], kh * kw * cin)
    return win @ k.reshape(kh * kw * cin, cout)


def _maxpool(x, p):
    ph, pw = p
    B, H, W, C = x.shape
    H2, W2 = H // ph, W // pw
    x = x[:, :H2 * ph, :W2 * pw, :]
    return x.reshape(B, H2, ph, W2, pw, C).max(axis=(2, 4))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _lstm_layer(x, kernel, bias, reverse=False):
    # x: (T, B, D)  TF LSTMCell gate order: i, j(candidate), f, o ; forget_bias=1.0
    T, B, _ = x.shape
    n = kernel.shape[1] // 4
    h = np.zeros((B, n), dtype=np.float32)
    c = np.zeros((B, n), dtype=np.float32)
    out = np.zeros((T, B, n), dtype=np.float32)
    steps = range(T - 1, -1, -1) if reverse else range(T)
    for t in steps:
        z = np.concatenate([x[t], h], axis=1) @ kernel + bias
        i, j, f, o = np.split(z, 4, axis=1)
        c = _sigmoid(f + 1.0) * c + _sigmoid(i) * np.tanh(j)
        h = _sigmoid(o) * np.tanh(c)
        out[t] = h
    return out


class NumpyHTR:
    def __init__(self, weights_path, char_list):
        w = np.load(weights_path)
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.chars = char_list

    def logits(self, img):
        """img: (W,H) float array as produced by the preprocessor. Returns (T, C) logits."""
        w = self.w
        x = img[None, :, :, None].astype(np.float32)
        for i in range(5):
            k = w['Variable' if i == 0 else 'Variable_%d' % i]
            bn = 'batch_normalization' + ('' if i == 0 else '_%d' % i)
            x = _conv_same(x, k)
            x = (x - w[bn + '/moving_mean']) / np.sqrt(w[bn + '/moving_variance'] + BN_EPS) * w[bn + '/gamma'] + w[bn + '/beta']
            x = np.maximum(x, 0)
            x = _maxpool(x, POOLS[i])
        x = x[:, :, 0, :]                      # B,T,F
        seq = x.transpose(1, 0, 2)             # T,B,F
        fw = seq
        bw = seq[::-1]
        for l in range(2):
            kern = w['bidirectional_rnn/fw/multi_rnn_cell/cell_%d/lstm_cell/kernel' % l]
            bias = w['bidirectional_rnn/fw/multi_rnn_cell/cell_%d/lstm_cell/bias' % l]
            fw = _lstm_layer(fw, kern, bias)
            bw = _lstm_layer(bw, kern, bias)
        bw = bw[::-1]
        cat = np.concatenate([fw, bw], axis=2)            # T,B,512
        proj = w['Variable_5'].reshape(512, -1)
        return (cat[:, 0, :] @ proj)                      # T,C

    # --- CTC -------------------------------------------------------------
    @staticmethod
    def log_softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    def beam_search(self, logits, beam_width=50):
        """CTC prefix beam search; blank is the last class. Returns list of label ids."""
        lp = self.log_softmax(logits)
        T, C = lp.shape
        blank = C - 1
        NEG = -1e30
        lse = np.logaddexp
        beams = {(): (0.0, NEG)}  # prefix -> (log p_blank_end, log p_nonblank_end)
        for t in range(T):
            nxt = {}
            def add(pref, pb, pnb):
                ob, onb = nxt.get(pref, (NEG, NEG))
                nxt[pref] = (lse(ob, pb), lse(onb, pnb))
            row = lp[t]
            cand = np.argsort(row)[-12:]  # prune to likely symbols (plus blank below)
            for pref, (pb, pnb) in beams.items():
                ptot = lse(pb, pnb)
                add(pref, ptot + row[blank], NEG)
                for c in cand:
                    if c == blank:
                        continue
                    p = row[c]
                    if pref and pref[-1] == c:
                        add(pref + (int(c),), NEG, pb + p)   # repeat only after blank
                        add(pref, NEG, pnb + p)              # collapse into same prefix
                    else:
                        add(pref + (int(c),), NEG, ptot + p)
            beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam_width])
        best = max(beams.items(), key=lambda kv: lse(*kv[1]))[0]
        return list(best)

    def ctc_neg_log_likelihood(self, logits, labels):
        lp = self.log_softmax(logits)
        T, C = lp.shape
        blank = C - 1
        NEG = -1e30
        ext = [blank]
        for l in labels:
            ext += [l, blank]
        S = len(ext)
        a = np.full(S, NEG)
        a[0] = lp[0, blank]
        if S > 1:
            a[1] = lp[0, ext[1]]
        for t in range(1, T):
            n = np.full(S, NEG)
            for s in range(S):
                v = a[s]
                if s > 0:
                    v = np.logaddexp(v, a[s - 1])
                if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                    v = np.logaddexp(v, a[s - 2])
                n[s] = v + lp[t, ext[s]]
            a = n
        ll = np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1]
        return -ll

    def infer(self, img):
        logits = self.logits(img)
        ids = self.beam_search(logits)
        text = ''.join(self.chars[i] for i in ids)
        prob = float(np.exp(-self.ctc_neg_log_likelihood(logits, ids)))
        return text, prob
