"""Training loops (PyTorch): self-supervised pre-training, supervised fine-tuning, prediction, attention export."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def _batches(n, bs, shuffle, rng):
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def pretrain_encoder(model, X, A, tcfg, device, seed):
    """Denoising graph-autoencoder pre-training. Uses NO labels. Give it TRAINING subjects only."""
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["pretrain_lr"], weight_decay=tcfg["weight_decay"])
    Xt, At = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)
    history = []
    for _ in range(tcfg["pretrain_epochs"]):
        tot, n = 0.0, 0
        for b in _batches(len(Xt), tcfg["batch_size"], True, rng):
            x, a = Xt[b].to(device), At[b].to(device)
            keep = (torch.rand(x.shape[0], x.shape[1], 1, device=device) >= tcfg["mask_ratio"]).float()
            _, nodes, _ = model.encode(x * keep, a)
            x_hat, a_hat = model.reconstruct(nodes)
            loss = tcfg["lambda_node"] * F.mse_loss(x_hat, x) + tcfg["lambda_adj"] * F.mse_loss(a_hat, a)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
            n += len(b)
        history.append(tot / max(n, 1))
    return history


@torch.no_grad()
def predict(model, X, A, device, batch_size=32):
    """Return (probability of ADHD, graph embeddings)."""
    model.eval().to(device)
    Xt, At = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)
    probs, embs = [], []
    for b in _batches(len(Xt), batch_size, False, None):
        logits, g, _ = model(Xt[b].to(device), At[b].to(device))
        probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
        embs.append(g.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def train_classifier(model, Xtr, Atr, ytr, tcfg, device, seed, Xva=None, Ava=None, yva=None,
                     lr=None, epochs=None):
    """Fine-tune for ADHD vs HC with class-weighted cross-entropy.
    With validation data: early stopping on validation loss, best weights restored.
    Without: trains for exactly `epochs`.
    Returns (history dict, best_epoch)."""
    rng = np.random.default_rng(seed)
    model.to(device)
    lr = lr or tcfg["lr"]
    epochs = epochs or tcfg["finetune_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    counts = np.bincount(np.asarray(ytr).astype(int), minlength=2).astype(float)
    w = torch.tensor(len(ytr) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xt, At = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Atr, dtype=torch.float32)
    yt = torch.as_tensor(np.asarray(ytr), dtype=torch.long)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": []}
    best_loss, best_epoch, best_state, bad = float("inf"), 0, None, 0

    for ep in range(epochs):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for b in _batches(len(Xt), tcfg["batch_size"], True, rng):
            x, a, y = Xt[b].to(device), At[b].to(device), yt[b].to(device)
            logits, _, _ = model(x, a)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(b)
        hist["train_loss"].append(tot / n)
        hist["train_acc"].append(correct / n)

        if Xva is not None:
            model.eval()
            with torch.no_grad():
                Xv, Av = torch.as_tensor(Xva, dtype=torch.float32), torch.as_tensor(Ava, dtype=torch.float32)
                yv = torch.as_tensor(np.asarray(yva), dtype=torch.long)
                vl, vp = [], []
                for b in _batches(len(Xv), tcfg["batch_size"], False, None):
                    lg, _, _ = model(Xv[b].to(device), Av[b].to(device))
                    vl.append(F.cross_entropy(lg, yv[b].to(device), weight=w, reduction="sum").item())
                    vp.append(torch.softmax(lg, -1)[:, 1].cpu().numpy())
                vp = np.concatenate(vp)
                val_loss = sum(vl) / len(yv)
                val_acc = float(((vp >= 0.5).astype(int) == np.asarray(yva)).mean())
                val_auc = roc_auc_score(yva, vp) if len(np.unique(yva)) == 2 else float("nan")
            hist["val_loss"].append(val_loss)
            hist["val_acc"].append(val_acc)
            hist["val_auc"].append(val_auc)
            if val_loss < best_loss - 1e-4:
                best_loss, best_epoch, bad = val_loss, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= tcfg["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs - 1
    return hist, best_epoch


@torch.no_grad()
def extract_attention(model, X, A, y, device, batch_size=8):
    """Attention summaries for interpretation (Graph Transformer only).

    cls_attn : S x N   how much the classification token (or, without a token, the average node) attends to each region
    nn_attn_{hc,adhd}: N x N   mean region-to-region attention per class
    All averaged over layers and heads. Attention = what the model looked at, NOT proof of causal importance.
    """
    model.eval().to(device)
    Xt, At = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)
    y = np.asarray(y).astype(int)
    cls_list = []
    nn_sum = {0: 0.0, 1: 0.0}
    cnt = {0: 0, 1: 0}
    off = 1 if model.use_cls else 0
    idx0 = 0
    for b in _batches(len(Xt), batch_size, False, None):
        _, _, attns = model(Xt[b].to(device), At[b].to(device), return_attn=True)
        att = torch.stack(attns, 0).mean(dim=(0, 2))                     # B x T x T (mean over layers and heads)
        cls_list.append((att[:, 0, 1:] if model.use_cls else att.mean(dim=1)).cpu().numpy())
        node_att = att[:, off:, off:].cpu().numpy()                      # B x N x N
        for j, yy in enumerate(y[b]):
            nn_sum[yy] = nn_sum[yy] + node_att[j]
            cnt[yy] += 1
    out = {"cls_attn": np.concatenate(cls_list)}
    for c, name in ((0, "nn_attn_hc"), (1, "nn_attn_adhd")):
        out[name] = (nn_sum[c] / cnt[c]) if cnt[c] else np.zeros((X.shape[1], X.shape[1]))
    return out
