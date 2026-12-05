#!/usr/bin/env python3
"""JAX-TPU Self-Evolving Swarm ML Scientist Engine.

Exploits TPU XLA compilation and `jax.vmap` across folds/populations to train four
genuinely orthogonal, TPU-native tabular paradigms plus a Quality-Diversity MAP-Elites
evolutionary meta-swarm and an RL-style Thompson Sampling paradigm allocator:

  1. TabMPLRSwarm             - BatchEnsemble Rank-1 (16-head) Periodic-PLR ResNet + SWA
  2. NeuralObliviousForestTPU - Differentiable Oblivious Decision Forest (NODE-style) + SWA
  3. TabRRetrievalTPU         - Differentiable Retrieval-Augmented Attention Network (self-masked)
  4. DiffLOOARDKernelTPU      - Exact Analytical LOO-CV Multi-Kernel ARD Machine (Cholesky)
  5. MAPElitesMetaSwarm       - Vectorized 2D Quality-Diversity Meta-Blender (strictly nested CV)
  6. ThompsonBanditParadigmAllocator - Bayesian Normal-Inverse-Gamma RL paradigm scheduler
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

# Ensure float32 precision on TPU matmuls (critical for Cholesky LOO & kernel distances)
jax.config.update("jax_default_matmul_precision", "highest")


def _prep_fold_arrays(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Pad per-fold training matrices so all F folds execute in one `jax.vmap` call."""
  uniq = np.unique(folds)
  n_folds = len(uniq)
  n_tr_max = max(len(X_folds[i][0]) for i in range(n_folds))
  n_va_max = max(len(X_folds[i][1]) for i in range(n_folds))
  n_te = len(X_folds[0][2])
  d = X_folds[0][0].shape[1]

  X_tr_pad = np.zeros((n_folds, n_tr_max, d), dtype=np.float32)
  y_tr_pad = np.zeros((n_folds, n_tr_max), dtype=np.float32)
  m_tr_pad = np.zeros((n_folds, n_tr_max), dtype=np.float32)
  X_va_pad = np.zeros((n_folds, n_va_max, d), dtype=np.float32)
  m_va_pad = np.zeros((n_folds, n_va_max), dtype=np.float32)
  X_te_arr = np.zeros((n_folds, n_te, d), dtype=np.float32)
  y_mu = np.zeros(n_folds, dtype=np.float32)
  y_sd = np.ones(n_folds, dtype=np.float32)

  for i in range(n_folds):
    Xtr, Xva, Xte = X_folds[i]
    ytr = np.asarray(y_tr_list[i], dtype=np.float32)
    mu = float(np.mean(ytr))
    sd = max(float(np.std(ytr)), 1e-4)
    y_mu[i] = mu
    y_sd[i] = sd
    ntr, nva = len(Xtr), len(Xva)
    X_tr_pad[i, :ntr] = np.nan_to_num(Xtr, nan=0.0, posinf=6.0, neginf=-6.0)
    y_tr_pad[i, :ntr] = (ytr - mu) / sd
    m_tr_pad[i, :ntr] = 1.0
    X_va_pad[i, :nva] = np.nan_to_num(Xva, nan=0.0, posinf=6.0, neginf=-6.0)
    m_va_pad[i, :nva] = 1.0
    X_te_arr[i] = np.nan_to_num(Xte, nan=0.0, posinf=6.0, neginf=-6.0)

  return (
      jnp.asarray(X_tr_pad),
      jnp.asarray(y_tr_pad),
      jnp.asarray(m_tr_pad),
      jnp.asarray(X_va_pad),
      jnp.asarray(m_va_pad),
      jnp.asarray(X_te_arr),
      jnp.asarray(y_mu),
      jnp.asarray(y_sd),
  )


def _pseudo_huber(pred: jnp.ndarray, target: jnp.ndarray, delta: float) -> jnp.ndarray:
  r = pred - target
  d = jnp.maximum(delta, 1e-3)
  return (d * d) * (jnp.sqrt(1.0 + (r / d) ** 2) - 1.0)


def _tree_add(a: Any, b: Any) -> Any:
  return jax.tree_util.tree_map(lambda x, y: x + y, a, b)


def _tree_scale(a: Any, s: float) -> Any:
  return jax.tree_util.tree_map(lambda x: x * s, a)


def _layer_norm(x: jnp.ndarray, g: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
  mu = jnp.mean(x, axis=-1, keepdims=True)
  var = jnp.var(x, axis=-1, keepdims=True)
  return g * (x - mu) * jax.lax.rsqrt(var + eps) + b


# ---------------------------------------------------------------------------
# Paradigm 1: TabMPLRSwarm (16-Head BatchEnsemble Periodic-PLR ResNet + SWA)
# ---------------------------------------------------------------------------
def fit_predict_tabm_plr_swarm(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    n_heads: int = 16,
    n_freqs: int = 8,
    d_hidden: int = 96,
    n_blocks: int = 2,
    epochs: int = 72,
    swa_start: int = 44,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    huber_delta: float = 0.25,
    seed: int = 42,
) -> dict[str, np.ndarray]:
  """Train a 16-head BatchEnsemble Periodic-PLR ResNet across all folds via `jax.vmap`."""
  X_tr, y_tr, m_tr, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  n_folds, n_tr_max, d_in = X_tr.shape
  in_dim = d_in * (2 * n_freqs + 1)
  n_batches = max(1, (n_tr_max + batch_size - 1) // batch_size)
  padded_len = n_batches * batch_size

  def init_params(key: jax.Array) -> dict[str, Any]:
    keys = jax.random.split(key, 6 + n_blocks * 4)
    k_i = 0
    freqs = jax.random.normal(keys[k_i], (d_in, n_freqs)) * 0.22
    k_i += 1
    in_w = jax.random.normal(keys[k_i], (in_dim, d_hidden)) * jnp.sqrt(2.0 / in_dim)
    k_i += 1
    in_b = jnp.zeros((d_hidden,))
    in_r = 1.0 + jax.random.normal(keys[k_i], (n_heads, in_dim)) * 0.15
    k_i += 1
    in_s = 1.0 + jax.random.normal(keys[k_i], (n_heads, d_hidden)) * 0.15
    k_i += 1

    blocks = []
    for _ in range(n_blocks):
      blk = {
          "ln1_g": jnp.ones((d_hidden,)),
          "ln1_b": jnp.zeros((d_hidden,)),
          "w1": jax.random.normal(keys[k_i], (d_hidden, d_hidden)) * jnp.sqrt(2.0 / d_hidden),
          "b1": jnp.zeros((d_hidden,)),
          "r1": 1.0 + jax.random.normal(keys[k_i + 1], (n_heads, d_hidden)) * 0.12,
          "s1": 1.0 + jax.random.normal(keys[k_i + 1], (n_heads, d_hidden)) * 0.12,
          "ln2_g": jnp.ones((d_hidden,)),
          "ln2_b": jnp.zeros((d_hidden,)),
          "w2": jax.random.normal(keys[k_i + 2], (d_hidden, d_hidden)) * jnp.sqrt(1.0 / d_hidden),
          "b2": jnp.zeros((d_hidden,)),
          "r2": 1.0 + jax.random.normal(keys[k_i + 3], (n_heads, d_hidden)) * 0.12,
          "s2": 1.0 + jax.random.normal(keys[k_i + 3], (n_heads, d_hidden)) * 0.12,
      }
      k_i += 4
      blocks.append(blk)

    head_w = jax.random.normal(keys[-2], (n_heads, d_hidden)) * jnp.sqrt(1.0 / d_hidden)
    head_b = jnp.zeros((n_heads,))
    return {
        "freqs": freqs,
        "in_w": in_w,
        "in_b": in_b,
        "in_r": in_r,
        "in_s": in_s,
        "blocks": blocks,
        "head_w": head_w,
        "head_b": head_b,
    }

  def forward_heads(params: dict[str, Any], x: jnp.ndarray, key: jax.Array, train: bool) -> jnp.ndarray:
    v = 2.0 * jnp.pi * x[:, :, None] * params["freqs"][None, :, :]
    phi = jnp.concatenate([x, jnp.sin(v).reshape(x.shape[0], -1), jnp.cos(v).reshape(x.shape[0], -1)], axis=-1)
    # Broadcast across K heads -> (K, B, in_dim)
    h_in = phi[None, :, :] * params["in_r"][:, None, :]
    h = jnp.einsum("kbd,dh->kbh", h_in, params["in_w"]) * params["in_s"][:, None, :] + params["in_b"][None, None, :]
    h = jax.nn.silu(h)

    for idx_b, blk in enumerate(params["blocks"]):
      z = _layer_norm(h, blk["ln1_g"], blk["ln1_b"])
      z = jax.nn.silu(z)
      if train:
        k_d = jax.random.fold_in(key, idx_b * 2)
        keep = jax.random.bernoulli(k_d, 0.80, z.shape)
        z = jnp.where(keep, z / 0.80, 0.0)
      z = jnp.einsum("kbd,dh->kbh", z * blk["r1"][:, None, :], blk["w1"]) * blk["s1"][:, None, :] + blk["b1"][None, None, :]
      z = _layer_norm(z, blk["ln2_g"], blk["ln2_b"])
      z = jax.nn.silu(z)
      if train:
        k_d2 = jax.random.fold_in(key, idx_b * 2 + 1)
        keep2 = jax.random.bernoulli(k_d2, 0.80, z.shape)
        z = jnp.where(keep2, z / 0.80, 0.0)
      z = jnp.einsum("kbd,dh->kbh", z * blk["r2"][:, None, :], blk["w2"]) * blk["s2"][:, None, :] + blk["b2"][None, None, :]
      h = h + z

    h = jax.nn.silu(h)
    return jnp.einsum("kbh,kh->kb", h, params["head_w"]) + params["head_b"][:, None]  # (K, B)

  total_steps = epochs * n_batches
  sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=0.05)
  optim = optax.chain(optax.clip_by_global_norm(1.5), optax.adamw(sched, weight_decay=weight_decay))

  def train_and_eval_fold(
      fold_key: jax.Array,
      x_f_tr: jnp.ndarray,
      y_f_tr: jnp.ndarray,
      m_f_tr: jnp.ndarray,
      x_f_va: jnp.ndarray,
      x_f_te: jnp.ndarray,
      mu_f: jnp.ndarray,
      sd_f: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    params = init_params(fold_key)
    opt_state = optim.init(params)
    delta_norm = huber_delta / jnp.maximum(sd_f, 1e-4)

    def batch_step(carry, batch_idx):
      p, os_st, step_k = carry
      xb, yb, mb = batch_idx
      step_k, sub_k = jax.random.split(step_k)

      def loss_fn(pr):
        preds = forward_heads(pr, xb, sub_k, train=True)  # (K, B)
        losses = _pseudo_huber(preds, yb[None, :], delta_norm) * mb[None, :]
        denom = jnp.maximum(jnp.sum(mb) * n_heads, 1.0)
        return jnp.sum(losses) / denom

      grads = jax.grad(loss_fn)(p)
      updates, os_st = optim.update(grads, os_st, p)
      p = optax.apply_updates(p, updates)
      return (p, os_st, step_k), None

    def epoch_step(carry, ep_idx):
      p, os_st, swa_p, swa_n, ep_k = carry
      ep_k, perm_k, step_k = jax.random.split(ep_k, 3)
      perm = jax.random.permutation(perm_k, n_tr_max)
      pad_extra = padded_len - n_tr_max
      if pad_extra > 0:
        perm = jnp.concatenate([perm, perm[:pad_extra]])
      xb_all = x_f_tr[perm].reshape(n_batches, batch_size, d_in)
      yb_all = y_f_tr[perm].reshape(n_batches, batch_size)
      mb_all = m_f_tr[perm].reshape(n_batches, batch_size)
      if pad_extra > 0:
        mb_flat = mb_all.reshape(-1)
        mb_flat = mb_flat.at[n_tr_max:].set(0.0)
        mb_all = mb_flat.reshape(n_batches, batch_size)

      (p, os_st, _), _ = jax.lax.scan(batch_step, (p, os_st, step_k), (xb_all, yb_all, mb_all))
      in_swa = ep_idx >= swa_start
      swa_p = jax.tree_util.tree_map(lambda a, b: jnp.where(in_swa, a + b, a), swa_p, p)
      swa_n = swa_n + jnp.where(in_swa, 1.0, 0.0)
      return (p, os_st, swa_p, swa_n, ep_k), None

    swa_init = _tree_scale(params, 0.0)
    (p_end, _, swa_sum, swa_cnt, _), _ = jax.lax.scan(
        epoch_step,
        (params, opt_state, swa_init, jnp.array(0.0, dtype=jnp.float32), fold_key),
        jnp.arange(epochs),
    )
    final_p = jax.tree_util.tree_map(
        lambda s, last: jnp.where(swa_cnt > 0.5, s / jnp.maximum(swa_cnt, 1.0), last),
        swa_sum,
        p_end,
    )
    va_heads = forward_heads(final_p, x_f_va, fold_key, train=False) * sd_f + mu_f
    te_heads = forward_heads(final_p, x_f_te, fold_key, train=False) * sd_f + mu_f
    return (
        jnp.mean(va_heads, axis=0),
        jnp.std(va_heads, axis=0),
        jnp.mean(te_heads, axis=0),
        jnp.std(te_heads, axis=0),
    )

  fold_keys = jax.random.split(jax.random.PRNGKey(seed), n_folds)
  va_mu, va_sd, te_mu_f, te_sd_f = jax.jit(jax.vmap(train_and_eval_fold))(
      fold_keys, X_tr, y_tr, m_tr, X_va, X_te, y_mu, y_sd
  )
  va_mu_np = np.asarray(va_mu)
  va_sd_np = np.asarray(va_sd)
  oof_pred = np.zeros(len(folds), dtype=float)
  oof_std = np.zeros(len(folds), dtype=float)
  for idx_f, f in enumerate(uniq):
    mask = folds == f
    nva = int(np.sum(mask))
    oof_pred[mask] = va_mu_np[idx_f, :nva]
    oof_std[mask] = va_sd_np[idx_f, :nva]
  test_pred = np.mean(np.asarray(te_mu_f), axis=0)
  test_std = np.mean(np.asarray(te_sd_f), axis=0)
  return {"oof": oof_pred, "test": test_pred, "oof_std": oof_std, "test_std": test_std}


# ---------------------------------------------------------------------------
# Paradigm 2: NeuralObliviousForestTPU (NODE-Style Differentiable Forest + SWA)
# ---------------------------------------------------------------------------
def fit_predict_neural_oblivious_forest(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    n_trees: int = 64,
    depth: int = 5,
    epochs: int = 75,
    swa_start: int = 48,
    batch_size: int = 64,
    lr: float = 1.5e-2,
    weight_decay: float = 1e-2,
    huber_delta: float = 0.25,
    seed: int = 101,
) -> dict[str, np.ndarray]:
  """Train an end-to-end differentiable Oblivious Decision Forest on TPU via `jax.vmap`."""
  X_tr, y_tr, m_tr, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  n_folds, n_tr_max, d_in = X_tr.shape
  n_leaves = 1 << depth
  n_batches = max(1, (n_tr_max + batch_size - 1) // batch_size)
  padded_len = n_batches * batch_size

  # Binary path table (n_leaves, depth) in {0, 1}
  bits_np = np.array([[(leaf >> bit) & 1 for bit in range(depth)] for leaf in range(n_leaves)], dtype=np.float32)
  bits = jnp.asarray(bits_np)

  def init_params(key: jax.Array) -> dict[str, jnp.ndarray]:
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {
        "feat_logits": jax.random.normal(k1, (n_trees, depth, d_in)) * 0.35,
        "thresh": jax.random.normal(k2, (n_trees, depth)) * 0.75,
        "log_scale": jnp.zeros((n_trees, depth)),
        "leaf_vals": jax.random.normal(k3, (n_trees, n_leaves)) * 0.25,
        "tree_logits": jnp.zeros((n_trees,)),
        "lin_w": jax.random.normal(k4, (d_in,)) * 0.02,
        "bias": jnp.array(0.0, dtype=jnp.float32),
    }

  def forward(params: dict[str, jnp.ndarray], x: jnp.ndarray, temp: jnp.ndarray) -> jnp.ndarray:
    fw = jax.nn.softmax(params["feat_logits"] / temp, axis=-1)  # (T, D, d_in)
    proj = jnp.einsum("bd,tld->btl", x, fw)  # (B, T, D)
    scale = jnp.exp(jnp.clip(params["log_scale"], -2.0, 3.0))
    g = jax.nn.sigmoid((proj - params["thresh"][None, :, :]) * scale[None, :, :])
    log_g1 = jnp.log(jnp.clip(g, 1e-6, 1.0 - 1e-6))
    log_g0 = jnp.log(jnp.clip(1.0 - g, 1e-6, 1.0 - 1e-6))
    # Sum over depth l: (B, T, n_leaves)
    log_p = jnp.einsum("btl,nl->btn", log_g1, bits) + jnp.einsum("btl,nl->btn", log_g0, 1.0 - bits)
    p_leaf = jnp.exp(log_p)
    tree_out = jnp.sum(p_leaf * params["leaf_vals"][None, :, :], axis=-1)  # (B, T)
    tree_w = jax.nn.softmax(params["tree_logits"])
    return jnp.sum(tree_out * tree_w[None, :], axis=-1) + x @ params["lin_w"] + params["bias"]

  total_steps = epochs * n_batches
  sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=0.05)
  optim = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(sched, weight_decay=weight_decay))

  def train_and_eval_fold(
      fold_key: jax.Array,
      x_f_tr: jnp.ndarray,
      y_f_tr: jnp.ndarray,
      m_f_tr: jnp.ndarray,
      x_f_va: jnp.ndarray,
      x_f_te: jnp.ndarray,
      mu_f: jnp.ndarray,
      sd_f: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray]:
    params = init_params(fold_key)
    opt_state = optim.init(params)
    delta_norm = huber_delta / jnp.maximum(sd_f, 1e-4)

    def epoch_step(carry, ep_idx):
      p, os_st, swa_p, swa_n, ep_k = carry
      ep_k, perm_k = jax.random.split(ep_k)
      temp = jnp.maximum(0.18, 1.0 - 0.82 * (ep_idx / max(1, epochs - 1)))
      perm = jax.random.permutation(perm_k, n_tr_max)
      pad_extra = padded_len - n_tr_max
      if pad_extra > 0:
        perm = jnp.concatenate([perm, perm[:pad_extra]])
      xb_all = x_f_tr[perm].reshape(n_batches, batch_size, d_in)
      yb_all = y_f_tr[perm].reshape(n_batches, batch_size)
      mb_all = m_f_tr[perm].reshape(n_batches, batch_size)
      if pad_extra > 0:
        mb_flat = mb_all.reshape(-1).at[n_tr_max:].set(0.0)
        mb_all = mb_flat.reshape(n_batches, batch_size)

      def batch_step(b_carry, batch):
        bp, bos = b_carry
        xb, yb, mb = batch

        def loss_fn(pr):
          pred = forward(pr, xb, temp)
          loss_vec = _pseudo_huber(pred, yb, delta_norm) * mb
          reg = 1e-3 * jnp.sum(pr["lin_w"] ** 2)
          return jnp.sum(loss_vec) / jnp.maximum(jnp.sum(mb), 1.0) + reg

        grads = jax.grad(loss_fn)(bp)
        updates, bos = optim.update(grads, bos, bp)
        bp = optax.apply_updates(bp, updates)
        return (bp, bos), None

      (p, os_st), _ = jax.lax.scan(batch_step, (p, os_st), (xb_all, yb_all, mb_all))
      in_swa = ep_idx >= swa_start
      swa_p = jax.tree_util.tree_map(lambda a, b: jnp.where(in_swa, a + b, a), swa_p, p)
      swa_n = swa_n + jnp.where(in_swa, 1.0, 0.0)
      return (p, os_st, swa_p, swa_n, ep_k), None

    swa_init = _tree_scale(params, 0.0)
    (p_end, _, swa_sum, swa_cnt, _), _ = jax.lax.scan(
        epoch_step,
        (params, opt_state, swa_init, jnp.array(0.0, dtype=jnp.float32), fold_key),
        jnp.arange(epochs),
    )
    final_p = jax.tree_util.tree_map(
        lambda s, last: jnp.where(swa_cnt > 0.5, s / jnp.maximum(swa_cnt, 1.0), last),
        swa_sum,
        p_end,
    )
    t_eval = jnp.array(0.18, dtype=jnp.float32)
    return (
        forward(final_p, x_f_va, t_eval) * sd_f + mu_f,
        forward(final_p, x_f_te, t_eval) * sd_f + mu_f,
    )

  fold_keys = jax.random.split(jax.random.PRNGKey(seed), n_folds)
  va_f, te_f = jax.jit(jax.vmap(train_and_eval_fold))(fold_keys, X_tr, y_tr, m_tr, X_va, X_te, y_mu, y_sd)
  va_np = np.asarray(va_f)
  oof_pred = np.zeros(len(folds), dtype=float)
  for idx_f, f in enumerate(uniq):
    mask = folds == f
    oof_pred[mask] = va_np[idx_f, : int(np.sum(mask))]
  return {"oof": oof_pred, "test": np.mean(np.asarray(te_f), axis=0)}


# ---------------------------------------------------------------------------
# Paradigm 3: TabRRetrievalTPU (Differentiable Retrieval-Augmented Network)
# ---------------------------------------------------------------------------
def fit_predict_tabr_retrieval(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    d_emb: int = 64,
    n_freqs: int = 6,
    epochs: int = 75,
    swa_start: int = 48,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
    huber_delta: float = 0.25,
    max_bank: int = 1536,
    seed: int = 202,
) -> dict[str, np.ndarray]:
  """Train a TabR-style retrieval-augmented attention network with strict self-masking."""
  X_tr_raw, y_tr_raw, m_tr_raw, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  n_folds, n_tr_max, d_in = X_tr_raw.shape
  bank_len = min(n_tr_max, max_bank)
  X_bank = X_tr_raw[:, :bank_len, :]
  y_bank = y_tr_raw[:, :bank_len]
  m_bank = m_tr_raw[:, :bank_len]

  in_dim = d_in * (2 * n_freqs + 1)
  n_batches = max(1, (n_tr_max + batch_size - 1) // batch_size)
  padded_len = n_batches * batch_size

  def init_params(key: jax.Array) -> dict[str, Any]:
    ks = jax.random.split(key, 9)
    return {
        "freqs": jax.random.normal(ks[0], (d_in, n_freqs)) * 0.22,
        "enc_w1": jax.random.normal(ks[1], (in_dim, d_emb)) * jnp.sqrt(2.0 / in_dim),
        "enc_b1": jnp.zeros((d_emb,)),
        "enc_g1": jnp.ones((d_emb,)),
        "enc_gb1": jnp.zeros((d_emb,)),
        "enc_w2": jax.random.normal(ks[2], (d_emb, d_emb)) * jnp.sqrt(1.0 / d_emb),
        "enc_b2": jnp.zeros((d_emb,)),
        "log_tau": jnp.array(jnp.log(2.5), dtype=jnp.float32),
        "ctx_w1": jax.random.normal(ks[3], (d_emb + 1, d_emb)) * jnp.sqrt(2.0 / (d_emb + 1)),
        "ctx_b1": jnp.zeros((d_emb,)),
        "head_w1": jax.random.normal(ks[4], (d_emb * 2, d_emb)) * jnp.sqrt(2.0 / (2 * d_emb)),
        "head_b1": jnp.zeros((d_emb,)),
        "head_w2": jax.random.normal(ks[5], (d_emb, 1)) * jnp.sqrt(1.0 / d_emb),
        "head_b2": jnp.zeros((1,)),
        "alpha_skip": jnp.array(0.0, dtype=jnp.float32),
    }

  def encode(params: dict[str, Any], x: jnp.ndarray) -> jnp.ndarray:
    v = 2.0 * jnp.pi * x[:, :, None] * params["freqs"][None, :, :]
    phi = jnp.concatenate([x, jnp.sin(v).reshape(x.shape[0], -1), jnp.cos(v).reshape(x.shape[0], -1)], axis=-1)
    h = jax.nn.silu(_layer_norm(phi @ params["enc_w1"] + params["enc_b1"], params["enc_g1"], params["enc_gb1"]))
    return h + jax.nn.silu(h @ params["enc_w2"] + params["enc_b2"])

  def forward(
      params: dict[str, Any],
      xq: jnp.ndarray,
      xb: jnp.ndarray,
      yb: jnp.ndarray,
      mb: jnp.ndarray,
      q_indices: jnp.ndarray | None,
  ) -> jnp.ndarray:
    zq = encode(params, xq)  # (B, E)
    zk = encode(params, xb)  # (M, E)
    q2 = jnp.sum(zq * zq, axis=-1, keepdims=True)
    k2 = jnp.sum(zk * zk, axis=-1, keepdims=True).T
    d2 = jnp.maximum(q2 + k2 - 2.0 * (zq @ zk.T), 0.0)
    tau = jnp.exp(jnp.clip(params["log_tau"], -2.0, 4.0))
    logits = -d2 / tau
    logits = jnp.where(mb[None, :] > 0.5, logits, -1e9)
    if q_indices is not None:
      # Strict diagonal self-mask so query row i never attends to bank row i
      self_mask = q_indices[:, None] == jnp.arange(bank_len)[None, :]
      logits = jnp.where(self_mask, -1e9, logits)
    attn = jax.nn.softmax(logits, axis=-1)  # (B, M)
    y_ret = attn @ yb  # (B,)
    dz = attn @ zk - zq  # (B, E)
    ctx = jax.nn.silu(jnp.concatenate([dz, y_ret[:, None]], axis=-1) @ params["ctx_w1"] + params["ctx_b1"])
    h = jax.nn.silu(jnp.concatenate([zq, ctx], axis=-1) @ params["head_w1"] + params["head_b1"])
    res = (h @ params["head_w2"] + params["head_b2"]).squeeze(-1)
    w_skip = jax.nn.sigmoid(params["alpha_skip"])
    return w_skip * y_ret + res

  total_steps = epochs * n_batches
  sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=0.05)
  optim = optax.chain(optax.clip_by_global_norm(1.5), optax.adamw(sched, weight_decay=weight_decay))

  def train_and_eval_fold(
      fold_key: jax.Array,
      x_f_tr: jnp.ndarray,
      y_f_tr: jnp.ndarray,
      m_f_tr: jnp.ndarray,
      x_f_bk: jnp.ndarray,
      y_f_bk: jnp.ndarray,
      m_f_bk: jnp.ndarray,
      x_f_va: jnp.ndarray,
      x_f_te: jnp.ndarray,
      mu_f: jnp.ndarray,
      sd_f: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray]:
    params = init_params(fold_key)
    opt_state = optim.init(params)
    delta_norm = huber_delta / jnp.maximum(sd_f, 1e-4)

    def epoch_step(carry, ep_idx):
      p, os_st, swa_p, swa_n, ep_k = carry
      ep_k, perm_k = jax.random.split(ep_k)
      perm = jax.random.permutation(perm_k, n_tr_max)
      pad_extra = padded_len - n_tr_max
      if pad_extra > 0:
        perm = jnp.concatenate([perm, perm[:pad_extra]])
      idx_all = perm.reshape(n_batches, batch_size)
      xb_all = x_f_tr[perm].reshape(n_batches, batch_size, d_in)
      yb_all = y_f_tr[perm].reshape(n_batches, batch_size)
      mb_all = m_f_tr[perm].reshape(n_batches, batch_size)
      if pad_extra > 0:
        mb_flat = mb_all.reshape(-1).at[n_tr_max:].set(0.0)
        mb_all = mb_flat.reshape(n_batches, batch_size)

      def batch_step(b_carry, batch):
        bp, bos = b_carry
        xq, yq, mq, qi = batch

        def loss_fn(pr):
          pred = forward(pr, xq, x_f_bk, y_f_bk, m_f_bk, qi)
          return jnp.sum(_pseudo_huber(pred, yq, delta_norm) * mq) / jnp.maximum(jnp.sum(mq), 1.0)

        grads = jax.grad(loss_fn)(bp)
        updates, bos = optim.update(grads, bos, bp)
        bp = optax.apply_updates(bp, updates)
        return (bp, bos), None

      (p, os_st), _ = jax.lax.scan(batch_step, (p, os_st), (xb_all, yb_all, mb_all, idx_all))
      in_swa = ep_idx >= swa_start
      swa_p = jax.tree_util.tree_map(lambda a, b: jnp.where(in_swa, a + b, a), swa_p, p)
      swa_n = swa_n + jnp.where(in_swa, 1.0, 0.0)
      return (p, os_st, swa_p, swa_n, ep_k), None

    swa_init = _tree_scale(params, 0.0)
    (p_end, _, swa_sum, swa_cnt, _), _ = jax.lax.scan(
        epoch_step,
        (params, opt_state, swa_init, jnp.array(0.0, dtype=jnp.float32), fold_key),
        jnp.arange(epochs),
    )
    final_p = jax.tree_util.tree_map(
        lambda s, last: jnp.where(swa_cnt > 0.5, s / jnp.maximum(swa_cnt, 1.0), last),
        swa_sum,
        p_end,
    )
    return (
        forward(final_p, x_f_va, x_f_bk, y_f_bk, m_f_bk, None) * sd_f + mu_f,
        forward(final_p, x_f_te, x_f_bk, y_f_bk, m_f_bk, None) * sd_f + mu_f,
    )

  fold_keys = jax.random.split(jax.random.PRNGKey(seed), n_folds)
  va_f, te_f = jax.jit(jax.vmap(train_and_eval_fold))(
      fold_keys, X_tr_raw, y_tr_raw, m_tr_raw, X_bank, y_bank, m_bank, X_va, X_te, y_mu, y_sd
  )
  va_np = np.asarray(va_f)
  oof_pred = np.zeros(len(folds), dtype=float)
  for idx_f, f in enumerate(uniq):
    mask = folds == f
    oof_pred[mask] = va_np[idx_f, : int(np.sum(mask))]
  return {"oof": oof_pred, "test": np.mean(np.asarray(te_f), axis=0)}


# ---------------------------------------------------------------------------
# Paradigm 4: DiffLOOARDKernelTPU (Exact Analytical LOO-CV Multi-Kernel ARD)
# ---------------------------------------------------------------------------
def fit_predict_diff_loo_ard_kernel(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    steps: int = 80,
    lr: float = 0.06,
    max_n: int = 1800,
    seed: int = 303,
) -> dict[str, np.ndarray]:
  """Learn ARD lengthscales & kernel mixture weights by differentiating exact LOO-CV."""
  uniq = np.unique(folds)
  n_folds = len(uniq)
  n_te = len(X_folds[0][2])
  oof_pred = np.zeros(len(folds), dtype=float)
  oof_std = np.zeros(len(folds), dtype=float)
  te_pred = np.zeros(n_te, dtype=float)
  te_std = np.zeros(n_te, dtype=float)

  def _kernel_matrix(X1: jnp.ndarray, X2: jnp.ndarray, params: dict[str, jnp.ndarray]) -> jnp.ndarray:
    ls = jnp.exp(jnp.clip(params["log_ls"], -2.5, 4.5))
    x1s = X1 / ls[None, :]
    x2s = X2 / ls[None, :]
    d_eff = jnp.maximum(jnp.sum(1.0 / (ls ** 2)), 1.0)
    n1 = jnp.sum(x1s * x1s, axis=-1, keepdims=True)
    n2 = jnp.sum(x2s * x2s, axis=-1, keepdims=True).T
    dot = x1s @ x2s.T
    d2 = jnp.maximum(n1 + n2 - 2.0 * dot, 0.0)
    d = jnp.sqrt(d2 + 1e-6)
    s3d = jnp.sqrt(3.0) * d
    k_mat = (1.0 + s3d) * jnp.exp(-s3d)
    k_lap = jnp.exp(-d)
    k_lin = dot / jnp.sqrt(jnp.asarray(X1.shape[1], dtype=jnp.float32))
    k_poly = (1.0 + 0.25 * k_lin) ** 2 / 1.5
    k_lin_norm = k_lin / jnp.maximum(jnp.sqrt(d_eff) * 0.25, 1.0)
    w = jax.nn.softmax(params["mix_logits"])
    return w[0] * k_mat + w[1] * k_lap + w[2] * k_poly + w[3] * k_lin_norm

  @jax.jit
  def _optimize_and_predict_one_fold(
      Xtr: jnp.ndarray,
      ytr: jnp.ndarray,
      Xva: jnp.ndarray,
      Xte: jnp.ndarray,
  ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    n, d = Xtr.shape
    eye_n = jnp.eye(n, dtype=jnp.float32)
    params = {
        "log_ls": jnp.full((d,), jnp.log(jnp.sqrt(float(d))), dtype=jnp.float32),
        "mix_logits": jnp.array([0.8, 0.4, 0.0, -0.4], dtype=jnp.float32),
        "log_reg": jnp.array(-2.2, dtype=jnp.float32),
    }
    optim = optax.adam(lr)
    opt_state = optim.init(params)

    def loo_loss(pr):
      K = _kernel_matrix(Xtr, Xtr, pr)
      reg = jnp.exp(jnp.clip(pr["log_reg"], -7.5, 2.5)) + 5e-4
      A = K + reg * eye_n
      L = jnp.linalg.cholesky(A)
      alpha = jax.scipy.linalg.cho_solve((L, True), ytr)
      A_inv = jax.scipy.linalg.cho_solve((L, True), eye_n)
      diag_inv = jnp.maximum(jnp.diag(A_inv), 1e-5)
      r_loo = alpha / diag_inv
      # Robust Huber LOO objective + mild ARD prior
      mse_loo = jnp.mean(_pseudo_huber(r_loo, jnp.zeros_like(r_loo), 0.35))
      prior = 2e-3 * jnp.mean((pr["log_ls"] - jnp.log(jnp.sqrt(float(d)))) ** 2)
      return mse_loo + prior

    def step_fn(carry, _):
      pr, os_st = carry
      grads = jax.grad(loo_loss)(pr)
      grads = jax.tree_util.tree_map(lambda g: jnp.clip(jnp.nan_to_num(g, nan=0.0), -5.0, 5.0), grads)
      updates, os_st = optim.update(grads, os_st, pr)
      pr = optax.apply_updates(pr, updates)
      return (pr, os_st), None

    (best_p, _), _ = jax.lax.scan(step_fn, (params, opt_state), None, length=steps)
    K_tr = _kernel_matrix(Xtr, Xtr, best_p)
    reg = jnp.exp(jnp.clip(best_p["log_reg"], -7.5, 2.5)) + 5e-4
    L = jnp.linalg.cholesky(K_tr + reg * eye_n)
    alpha = jax.scipy.linalg.cho_solve((L, True), ytr)

    def _pred_with_std(Xq: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
      Kq = _kernel_matrix(Xq, Xtr, best_p)
      mu = Kq @ alpha
      V = jax.scipy.linalg.solve_triangular(L, Kq.T, lower=True)
      k_diag = jnp.ones((Xq.shape[0],), dtype=jnp.float32) * (
          jax.nn.softmax(best_p["mix_logits"])[0]
          + jax.nn.softmax(best_p["mix_logits"])[1]
          + jax.nn.softmax(best_p["mix_logits"])[2] / 1.5
          + 0.25
      )
      var = jnp.maximum(k_diag - jnp.sum(V * V, axis=0), 1e-5)
      return mu, jnp.sqrt(var)

    va_m, va_s = _pred_with_std(Xva)
    te_m, te_s = _pred_with_std(Xte)
    return va_m, va_s, te_m, te_s

  rng = np.random.default_rng(seed)
  for idx_f, f in enumerate(uniq):
    Xtr, Xva, Xte = X_folds[idx_f]
    ytr = np.asarray(y_tr_list[idx_f], dtype=np.float32)
    if len(Xtr) > max_n:
      sub = rng.choice(len(Xtr), size=max_n, replace=False)
      Xtr_use, ytr_use = Xtr[sub], ytr[sub]
    else:
      Xtr_use, ytr_use = Xtr, ytr
    mu = float(np.mean(ytr_use))
    sd = max(float(np.std(ytr_use)), 1e-4)
    y_norm = jnp.asarray((ytr_use - mu) / sd, dtype=jnp.float32)
    va_m, va_s, te_m, te_s = _optimize_and_predict_one_fold(
        jnp.asarray(np.nan_to_num(Xtr_use), dtype=jnp.float32),
        y_norm,
        jnp.asarray(np.nan_to_num(Xva), dtype=jnp.float32),
        jnp.asarray(np.nan_to_num(Xte), dtype=jnp.float32),
    )
    mask = folds == f
    oof_pred[mask] = np.asarray(va_m) * sd + mu
    oof_std[mask] = np.asarray(va_s) * sd
    te_pred += (np.asarray(te_m) * sd + mu) / n_folds
    te_std += (np.asarray(te_s) * sd) / n_folds

  return {"oof": oof_pred, "test": te_pred, "oof_std": oof_std, "test_std": te_std}


# ---------------------------------------------------------------------------
# Paradigm 5: MAPElitesMetaSwarm (JAX-TPU Vectorized Quality-Diversity Blender)
# ---------------------------------------------------------------------------
def run_map_elites_meta_swarm(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    P_test: np.ndarray,
    tree_mask: np.ndarray,
    lin_mask: np.ndarray,
    n_gens: int = 40,
    batch_pop: int = 128,
    grid_bins: int = 6,
    huber_delta: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
  """Strictly nested-CV Quality-Diversity MAP-Elites Meta-Blender vectorized via `jax.vmap`."""
  N, M = P_oof.shape
  uniq = np.unique(folds)
  nested_oof = np.zeros(N, dtype=float)
  nested_test = np.zeros(len(P_test), dtype=float)
  tree_m = jnp.asarray(tree_mask.astype(np.float32))
  lin_m = jnp.asarray(lin_mask.astype(np.float32))

  def _decode_and_eval(genome: jnp.ndarray, P: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # genome layout: [mode_logit(5), w_a(M), w_b(M), p_power(1), thr(1), gamma(1), max_dev(1)]
    mode = jnp.argmax(genome[:5])
    wa = jax.nn.softmax(genome[5 : 5 + M])
    wb = jax.nn.softmax(genome[5 + M : 5 + 2 * M])
    p_pow = jnp.clip(genome[5 + 2 * M], 0.25, 2.5)
    thr = genome[5 + 2 * M + 1]
    gamma = jnp.exp(jnp.clip(genome[5 + 2 * M + 2], -1.0, 2.5))
    max_dev = jnp.clip(jnp.abs(genome[5 + 2 * M + 3]), 0.08, 0.35)

    p_arith = P @ wa
    p_pos = jnp.maximum(P, 1e-4)
    p_power = jnp.power(jnp.sum((p_pos ** p_pow) * wa[None, :], axis=1), 1.0 / p_pow)

    # Regime-gated dual
    gate_reg = jax.nn.sigmoid((p_arith - thr) * gamma)
    p_regime = (1.0 - gate_reg) * p_arith + gate_reg * (P @ wb)

    # Uncertainty-gated disagreement blend (row std across models vs median std)
    row_sd = jnp.std(P, axis=1)
    gate_unc = jax.nn.sigmoid((row_sd - jnp.median(row_sd)) * gamma * 4.0)
    p_unc = (1.0 - gate_unc) * p_arith + gate_unc * (P @ wb)

    # Soft-tail-guarded hybrid around wb anchor
    anchor = P @ wb
    p_guard = anchor + max_dev * jnp.tanh((p_arith - anchor) / max_dev)

    preds = jnp.stack([p_arith, p_power, p_regime, p_unc, p_guard], axis=0)[mode]

    # Behavioral descriptors in [0, 1] for 2D MAP-Elites grid
    w_eff = 0.5 * (wa + wb)
    entropy = -jnp.sum(w_eff * jnp.log(jnp.maximum(w_eff, 1e-8))) / jnp.maximum(jnp.log(float(M)), 1.0)
    tree_share = jnp.sum(w_eff * tree_m) / jnp.maximum(jnp.sum(tree_m) + 1e-6, 1e-6)
    lin_share = jnp.sum(w_eff * lin_m)
    beh_x = jnp.clip(entropy, 0.0, 0.999)
    beh_y = jnp.clip(0.5 + 0.5 * (jnp.sum(w_eff * tree_m) - lin_share), 0.0, 0.999)
    return preds, beh_x, beh_y

  g_dim = 5 + 2 * M + 4

  @jax.jit
  def _eval_pop_fold(pop: jnp.ndarray, P_tr: jnp.ndarray, y_tr: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    def _one(g):
      pr, bx, by = _decode_and_eval(g, P_tr)
      fit = -jnp.sqrt(jnp.mean((y_tr - pr) ** 2)) - 0.15 * jnp.mean(_pseudo_huber(pr, y_tr, huber_delta))
      return fit, bx, by

    return jax.vmap(_one)(pop)

  @jax.jit
  def _predict_single(g: jnp.ndarray, P: jnp.ndarray) -> jnp.ndarray:
    pr, _, _ = _decode_and_eval(g, P)
    return pr

  rng = np.random.default_rng(seed)
  fold_modes = []
  for idx_f, f in enumerate(uniq):
    tr, va = folds != f, folds == f
    P_tr_j = jnp.asarray(P_oof[tr], dtype=jnp.float32)
    y_tr_j = jnp.asarray(y_true[tr], dtype=jnp.float32)
    y_med = float(np.median(y_true[tr]))

    # Archive grid: (grid_bins, grid_bins) storing (fitness, genome)
    arch_fit = np.full((grid_bins, grid_bins), -1e9, dtype=np.float32)
    arch_gen = np.zeros((grid_bins, grid_bins, g_dim), dtype=np.float32)

    # Seed initial population across all 5 modes + simplex priors
    pop_np = rng.normal(0.0, 0.6, size=(batch_pop, g_dim)).astype(np.float32)
    for i in range(batch_pop):
      pop_np[i, :5] = -2.0
      pop_np[i, i % 5] = 2.0
      pop_np[i, 5 + 2 * M] = 1.0
      pop_np[i, 5 + 2 * M + 1] = y_med
      pop_np[i, 5 + 2 * M + 2] = 0.5
      pop_np[i, 5 + 2 * M + 3] = 0.18

    for gen in range(n_gens):
      fits, bxs, bys = _eval_pop_fold(jnp.asarray(pop_np), P_tr_j, y_tr_j)
      fits_np, bxs_np, bys_np = np.asarray(fits), np.asarray(bxs), np.asarray(bys)
      for k in range(batch_pop):
        ix = min(grid_bins - 1, int(bxs_np[k] * grid_bins))
        iy = min(grid_bins - 1, int(bys_np[k] * grid_bins))
        if fits_np[k] > arch_fit[ix, iy]:
          arch_fit[ix, iy] = fits_np[k]
          arch_gen[ix, iy] = pop_np[k]

      filled = np.argwhere(arch_fit > -1e8)
      next_pop = np.zeros_like(pop_np)
      scale_mut = 0.35 * (0.96 ** gen)
      for k in range(batch_pop):
        p1 = filled[rng.integers(len(filled))]
        p2 = filled[rng.integers(len(filled))]
        g1 = arch_gen[p1[0], p1[1]]
        g2 = arch_gen[p2[0], p2[1]]
        alpha = rng.uniform(0.0, 1.0)
        child = alpha * g1 + (1.0 - alpha) * g2 + rng.normal(0.0, scale_mut, size=g_dim).astype(np.float32)
        if rng.random() < 0.15:
          child[:5] = -2.0
          child[rng.integers(5)] = 2.0
        next_pop[k] = child
      pop_np = next_pop

    best_flat = int(np.argmax(arch_fit))
    bx_best, by_best = divmod(best_flat, grid_bins)
    best_g = jnp.asarray(arch_gen[bx_best, by_best], dtype=jnp.float32)
    fold_modes.append(int(np.argmax(arch_gen[bx_best, by_best, :5])))
    nested_oof[va] = np.asarray(_predict_single(best_g, jnp.asarray(P_oof[va], dtype=jnp.float32)))
    nested_test += np.asarray(_predict_single(best_g, jnp.asarray(P_test, dtype=jnp.float32))) / len(uniq)

  mode_names = ["Simplex", "PowerMean", "RegimeDual", "UncGated", "TailGuardHybrid"]
  return {
      "oof": nested_oof,
      "test": nested_test,
      "fold_modes": [mode_names[m] for m in fold_modes],
      "cv_rmse": float(root_mean_squared_error(y_true, nested_oof)),
  }


# ---------------------------------------------------------------------------
# Paradigm 6: ThompsonBanditParadigmAllocator (RL Paradigm Scheduler)
# ---------------------------------------------------------------------------
class ThompsonBanditParadigmAllocator:
  """Bayesian Normal-Inverse-Gamma Thompson Sampling + UCB1 paradigm scheduler."""

  def __init__(self, families: list[str], seed: int = 42):
    self.rng = np.random.default_rng(seed)
    self.posteriors: dict[str, dict[str, float]] = {
        fam: {"n": 0.0, "mu": 0.0, "kappa": 1.0, "alpha": 2.0, "beta": 0.05}
        for fam in families
    }
    self.total_pulls = 0

  def update(self, family: str, reward: float) -> None:
    st = self.posteriors.setdefault(
        family, {"n": 0.0, "mu": 0.0, "kappa": 1.0, "alpha": 2.0, "beta": 0.05}
    )
    k0, mu0, a0, b0 = st["kappa"], st["mu"], st["alpha"], st["beta"]
    k1 = k0 + 1.0
    mu1 = (k0 * mu0 + reward) / k1
    a1 = a0 + 0.5
    b1 = b0 + 0.5 * (k0 / k1) * ((reward - mu0) ** 2)
    st.update({"n": st["n"] + 1.0, "mu": mu1, "kappa": k1, "alpha": a1, "beta": b1})
    self.total_pulls += 1

  def select_next_wave(self, k: int = 3, ucb_c: float = 0.25) -> list[tuple[str, float]]:
    scores = []
    t_log = np.log(max(self.total_pulls + 2, 2))
    for fam, st in self.posteriors.items():
      # Sample variance ~ InvGamma(alpha, beta), then mean ~ Normal(mu, var/kappa)
      prec = float(self.rng.gamma(st["alpha"], 1.0 / max(st["beta"], 1e-6)))
      var = 1.0 / max(prec, 1e-6)
      thompson = float(self.rng.normal(st["mu"], np.sqrt(var / max(st["kappa"], 1e-6))))
      ucb_bonus = ucb_c * np.sqrt(t_log / max(st["n"] + 1.0, 1.0))
      scores.append((fam, round(thompson + ucb_bonus, 5)))
    scores.sort(key=lambda x: -x[1])
    return scores[:k]


# ---------------------------------------------------------------------------
# Self-Test Benchmark on Real TPU / JAX Device
# ---------------------------------------------------------------------------
def run_selftest() -> None:
  from sklearn.datasets import load_diabetes

  print("JAX backend devices:", jax.devices())
  data = load_diabetes()
  X_all = data.data.astype(np.float32)
  y_all = data.target.astype(np.float32)

  bins = np.clip(np.floor((y_all - y_all.min()) / (y_all.max() - y_all.min() + 1e-6) * 4.99), 0, 4).astype(int)
  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  folds = np.zeros(len(y_all), dtype=int)
  for f, (_, va) in enumerate(skf.split(X_all, bins)):
    folds[va] = f

  # Split off 20% pseudo-test from X_all? Use full 5-fold CV + duplicate X_te proxy for shape check
  X_te_dummy = X_all[:40].copy()
  X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
  y_tr_list: list[np.ndarray] = []
  for f in range(5):
    tr, va = folds != f, folds == f
    imp = SimpleImputer(strategy="median")
    sc = RobustScaler()
    Xtr = np.clip(sc.fit_transform(imp.fit_transform(X_all[tr])), -6.0, 6.0)
    Xva = np.clip(sc.transform(imp.transform(X_all[va])), -6.0, 6.0)
    Xte = np.clip(sc.transform(imp.transform(X_te_dummy)), -6.0, 6.0)
    X_folds.append((Xtr, Xva, Xte))
    y_tr_list.append(y_all[tr])

  results: dict[str, dict[str, np.ndarray]] = {}
  specs = [
      ("TabMPLRSwarm_16H", fit_predict_tabm_plr_swarm, {"epochs": 48, "swa_start": 30}),
      ("NeuralObliviousForest", fit_predict_neural_oblivious_forest, {"epochs": 48, "swa_start": 30}),
      ("TabRRetrievalNet", fit_predict_tabr_retrieval, {"epochs": 48, "swa_start": 30}),
      ("DiffLOOARDKernel", fit_predict_diff_loo_ard_kernel, {"steps": 60}),
  ]

  bandit = ThompsonBanditParadigmAllocator([s[0] for s in specs], seed=42)
  best_single = float("inf")
  for name, fn, kw in specs:
    t0 = time.perf_counter()
    out = fn(X_folds, y_tr_list, folds, **kw)
    dt = time.perf_counter() - t0
    assert np.all(np.isfinite(out["oof"])), f"Non-finite OOF in {name}"
    assert np.all(np.isfinite(out["test"])), f"Non-finite test in {name}"
    rmse = float(root_mean_squared_error(y_all, out["oof"]))
    results[name] = out
    best_single = min(best_single, rmse)
    bandit.update(name, reward=max(0.0, 65.0 - rmse) / 10.0)
    print(f"  {name:24s} | CV RMSE: {rmse:.4f} | Time: {dt:.2f}s")

  P_oof = np.column_stack([results[k]["oof"] for k in results])
  P_te = np.column_stack([results[k]["test"] for k in results])
  t0 = time.perf_counter()
  swarm = run_map_elites_meta_swarm(
      P_oof,
      y_all,
      folds,
      P_te,
      tree_mask=np.array([0, 1, 0, 0]),
      lin_mask=np.array([0, 0, 1, 1]),
      n_gens=30,
      batch_pop=96,
      huber_delta=20.0,
      seed=42,
  )
  dt_sw = time.perf_counter() - t0
  assert np.all(np.isfinite(swarm["oof"])) and np.all(np.isfinite(swarm["test"]))
  print(
      f"  {'MAPElitesMetaSwarm':24s} | CV RMSE: {swarm['cv_rmse']:.4f} "
      f"(vs best single {best_single:.4f}) | Modes: {swarm['fold_modes']} | Time: {dt_sw:.2f}s"
  )
  print("Bandit next wave proposal:", bandit.select_next_wave(k=3))
  print("SELFTEST_PASSED_OK")


def main() -> None:
  parser = argparse.ArgumentParser(description="JAX-TPU Self-Evolving Swarm ML Scientist")
  parser.add_argument("--selftest", action="store_true", help="Run 5-fold TPU self-test suite")
  args = parser.parse_args()
  if args.selftest:
    run_selftest()


if __name__ == "__main__":
  main()
