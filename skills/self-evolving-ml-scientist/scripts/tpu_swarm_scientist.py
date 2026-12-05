#!/usr/bin/env python3
"""JAX-TPU Self-Evolving Swarm ML Scientist Engine.

Exploits TPU XLA compilation and `jax.vmap` across folds/populations to train
orthogonal TPU-native tabular paradigms plus evolutionary & multi-objective
meta-swarms and an RL-style Thompson Sampling paradigm allocator:

  1. TabMPLRSwarm             - BatchEnsemble Rank-1 (16/32-head) Periodic-PLR ResNet + SWA
  2. NeuralObliviousForestTPU - Differentiable Oblivious Decision Forest (NODE-style) + SWA
  3. TabRRetrievalTPU         - Differentiable Retrieval-Augmented Attention Network (self-masked)
  4. DiffLOOARDKernelTPU      - Exact Analytical LOO-CV Multi-Kernel ARD Machine (Cholesky)
  5. SpectralARDLOOKernel     - Composite Matern-3/2 + RBF + Quad/Lin ARD LOO-CV + IRLS
  6. DAETabMSemiSup           - Transductive Swap-Noise Denoising Autoencoder + TabM SWA
  7. NAMPairwiseAttnTPU       - Neural Additive Fourier Towers + Low-Rank Pairwise Attn
  8. PocketMoETPU             - Balanced Soft-Gated Mixture of Residual Experts on TPU
  9. MAPElitesMetaSwarm       - Vectorized 2D Quality-Diversity Meta-Blender (strictly nested CV)
 10. JointTailGuardES         - Joint Simplex Weights + Soft Tail-Guard Radii CEM/ES
 11. NSGA2ParetoMeta          - Multi-Objective NSGA-II (RMSE, Fold-Std, Tail Huber)
 12. ThompsonBanditParadigmAllocator - Bayesian Normal-Inverse-Gamma RL paradigm scheduler
"""

from __future__ import annotations

import argparse
import functools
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
  d = max(X_folds[i][0].shape[1] for i in range(n_folds))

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
    di = Xtr.shape[1]
    X_tr_pad[i, :ntr, :di] = np.nan_to_num(Xtr, nan=0.0, posinf=6.0, neginf=-6.0)
    y_tr_pad[i, :ntr] = (ytr - mu) / sd
    m_tr_pad[i, :ntr] = 1.0
    X_va_pad[i, :nva, :di] = np.nan_to_num(Xva, nan=0.0, posinf=6.0, neginf=-6.0)
    m_va_pad[i, :nva] = 1.0
    X_te_arr[i, :, :di] = np.nan_to_num(Xte, nan=0.0, posinf=6.0, neginf=-6.0)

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
  mode_names = ["Simplex", "PowerMean", "RegimeDual", "UncGated", "TailGuardHybrid"]
  fold_modes = []
  gen_history = []
  fold0_arch_cv = []
  fold0_arch_mode = []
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
      if idx_f == 0:
        bf = int(np.argmax(arch_fit))
        bxc, byc = divmod(bf, grid_bins)
        best_f = float(arch_fit[bxc, byc])
        win_m = mode_names[int(np.argmax(arch_gen[bxc, byc, :5]))]
        gen_history.append({
            "generation": int(gen + 1),
            "best_fitness": round(best_f, 6),
            "best_cv_rmse": round(float(-best_f), 6),
            "filled_cells": int(len(filled)),
            "winning_mode": win_m,
        })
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
    if idx_f == 0:
      fold0_arch_cv = np.where(arch_fit > -1e8, -arch_fit, np.nan).tolist()
      fold0_arch_mode = np.argmax(arch_gen[:, :, :5], axis=-1).tolist()
    best_g = jnp.asarray(arch_gen[bx_best, by_best], dtype=jnp.float32)
    fold_modes.append(int(np.argmax(arch_gen[bx_best, by_best, :5])))
    nested_oof[va] = np.asarray(_predict_single(best_g, jnp.asarray(P_oof[va], dtype=jnp.float32)))
    nested_test += np.asarray(_predict_single(best_g, jnp.asarray(P_test, dtype=jnp.float32))) / len(uniq)

  return {
      "oof": nested_oof,
      "test": nested_test,
      "fold_modes": [mode_names[m] for m in fold_modes],
      "cv_rmse": float(root_mean_squared_error(y_true, nested_oof)),
      "archive_cv": fold0_arch_cv,
      "archive_mode": fold0_arch_mode,
      "gen_history": gen_history,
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
# Paradigm 7: SpectralARDLOOKernel (Matern-3/2 + RBF + Quad/Lin ARD + IRLS)
# ---------------------------------------------------------------------------
def _spectral_kernel_mat(X1: jnp.ndarray, X2: jnp.ndarray, params: dict[str, jnp.ndarray]) -> jnp.ndarray:
  ls1 = jnp.exp(jnp.clip(params["log_ls1"], -2.5, 4.5))
  ls2 = jnp.exp(jnp.clip(params["log_ls2"], -2.5, 4.5))
  amps = jnp.exp(jnp.clip(params["log_amps"], -4.0, 2.5))

  a1, b1 = X1 / ls1[None, :], X2 / ls1[None, :]
  d2_1 = jnp.maximum(jnp.sum(a1 * a1, axis=-1, keepdims=True) + jnp.sum(b1 * b1, axis=-1, keepdims=True).T - 2.0 * (a1 @ b1.T), 0.0)
  s3d = jnp.sqrt(3.0) * jnp.sqrt(d2_1 + 1e-6)
  k_mat32 = (1.0 + s3d) * jnp.exp(-s3d)

  a2, b2 = X1 / ls2[None, :], X2 / ls2[None, :]
  d2_2 = jnp.maximum(jnp.sum(a2 * a2, axis=-1, keepdims=True) + jnp.sum(b2 * b2, axis=-1, keepdims=True).T - 2.0 * (a2 @ b2.T), 0.0)
  k_rbf = jnp.exp(-0.5 * d2_2)

  w_lin = jax.nn.softplus(params["w_lin"])
  ax1, ax2 = X1 * jnp.sqrt(w_lin)[None, :], X2 * jnp.sqrt(w_lin)[None, :]
  dot_n = (ax1 @ ax2.T) / jnp.sqrt(jnp.asarray(X1.shape[1], dtype=jnp.float32))
  k_quad = (1.0 + 0.25 * dot_n) ** 2 / 1.5
  k_lin = dot_n / jnp.maximum(jnp.sqrt(jnp.sum(w_lin) / float(X1.shape[1])), 1.0)
  return amps[0] * k_mat32 + amps[1] * k_rbf + amps[2] * k_quad + amps[3] * k_lin


@functools.partial(jax.jit, static_argnames=("steps",))
def _fit_spectral_ard_fold(
    Xtr: jnp.ndarray,
    ytr: jnp.ndarray,
    sw: jnp.ndarray,
    Xva: jnp.ndarray,
    Xte: jnp.ndarray,
    steps: int = 55,
):
  n, d = Xtr.shape
  eye_n = jnp.eye(n, dtype=jnp.float32)
  sqrt_w = jnp.sqrt(jnp.maximum(sw, 1e-4))
  y_w = sqrt_w * ytr
  init_ls = float(np.log(np.sqrt(float(d))))
  params = {
      "log_ls1": jnp.full((d,), init_ls, dtype=jnp.float32),
      "log_ls2": jnp.full((d,), init_ls + 0.35, dtype=jnp.float32),
      "w_lin": jnp.ones((d,), dtype=jnp.float32),
      "log_amps": jnp.array([0.0, -0.3, -0.6, -0.8], dtype=jnp.float32),
      "log_reg": jnp.array(-2.4, dtype=jnp.float32),
  }
  optim = optax.adam(0.045)
  opt_state = optim.init(params)

  def loo_loss(pr):
    K = _spectral_kernel_mat(Xtr, Xtr, pr)
    reg = jnp.exp(jnp.clip(pr["log_reg"], -7.0, 2.5)) + 5e-4
    Kw = (sqrt_w[:, None] * K) * sqrt_w[None, :]
    L = jnp.linalg.cholesky(Kw + reg * eye_n)
    alpha_w = jax.scipy.linalg.cho_solve((L, True), y_w)
    A_inv = jax.scipy.linalg.cho_solve((L, True), eye_n)
    diag_inv = jnp.maximum(jnp.diag(A_inv), 1e-5)
    r_loo = alpha_w / (sqrt_w * diag_inv)
    huber_loo = jnp.sum(sw * _pseudo_huber(r_loo, jnp.zeros_like(r_loo), 0.30)) / jnp.maximum(jnp.sum(sw), 1.0)
    reg_p = 1.5e-3 * (jnp.mean((pr["log_ls1"] - init_ls) ** 2) + jnp.mean((pr["log_ls2"] - (init_ls + 0.35)) ** 2))
    return huber_loo + reg_p

  def step_fn(carry, _):
    pr, st = carry
    grads = jax.grad(loo_loss)(pr)
    grads = jax.tree_util.tree_map(lambda g: jnp.clip(jnp.nan_to_num(g, nan=0.0), -5.0, 5.0), grads)
    upd, st = optim.update(grads, st, pr)
    return (optax.apply_updates(pr, upd), st), None

  (best_p, _), _ = jax.lax.scan(step_fn, (params, opt_state), None, length=steps)
  K_tr = _spectral_kernel_mat(Xtr, Xtr, best_p)
  reg = jnp.exp(jnp.clip(best_p["log_reg"], -7.0, 2.5)) + 5e-4
  Kw = (sqrt_w[:, None] * K_tr) * sqrt_w[None, :]
  L = jnp.linalg.cholesky(Kw + reg * eye_n)
  alpha_w = jax.scipy.linalg.cho_solve((L, True), y_w)
  alpha = sqrt_w * alpha_w
  A_inv = jax.scipy.linalg.cho_solve((L, True), eye_n)
  r_loo = alpha_w / (sqrt_w * jnp.maximum(jnp.diag(A_inv), 1e-5))

  amps = jnp.exp(jnp.clip(best_p["log_amps"], -4.0, 2.5))
  w_lin = jax.nn.softplus(best_p["w_lin"])
  lin_scale = jnp.maximum(jnp.sqrt(jnp.sum(w_lin) / float(d)), 1.0)
  inv_sqrt_d = 1.0 / jnp.sqrt(jnp.asarray(d, dtype=jnp.float32))

  def _pred(Xq: jnp.ndarray):
    Kq = _spectral_kernel_mat(Xq, Xtr, best_p)
    mu = Kq @ alpha
    V = jax.scipy.linalg.solve_triangular(L, (Kq * sqrt_w[None, :]).T, lower=True)
    xq_dot = jnp.sum((Xq * Xq) * w_lin[None, :], axis=-1) * inv_sqrt_d
    k_diag = amps[0] + amps[1] + amps[2] * ((1.0 + 0.25 * xq_dot) ** 2 / 1.5) + amps[3] * (xq_dot / lin_scale)
    var = jnp.maximum(k_diag - jnp.sum(V * V, axis=0), 1e-5)
    return mu, jnp.sqrt(var)

  va_m, va_s = _pred(Xva)
  te_m, te_s = _pred(Xte)
  return va_m, va_s, te_m, te_s, r_loo


def fit_predict_spectral_ard_loo_kernel(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    clean_masks: list[np.ndarray] | None = None,
    steps: int = 55,
    irls_iters: int = 2,
    irls_scale: float = 0.22,
) -> dict[str, np.ndarray]:
  """Exact differentiable composite Matern-3/2 + RBF + Quad/Lin ARD LOO-CV kernel with Cauchy IRLS."""
  X_tr, y_tr, m_tr, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  n_tr_total = len(folds)
  n_te = len(X_folds[0][2])
  oof_m, oof_s = np.zeros(n_tr_total, dtype=float), np.zeros(n_tr_total, dtype=float)
  te_m, te_s = np.zeros(n_te, dtype=float), np.zeros(n_te, dtype=float)

  for i, f_val in enumerate(uniq):
    va_idx = np.where(folds == f_val)[0]
    m_i = np.asarray(m_tr[i], dtype=np.float32)
    base_sw = np.where(m_i > 0.5, 1.0, 1e-4).astype(np.float32)
    if clean_masks is not None:
      cm = np.asarray(clean_masks[i], dtype=bool)
      cm_full = np.ones_like(m_i, dtype=bool)
      cm_full[: len(cm)] = cm
      base_sw = np.where((m_i > 0.5) & cm_full, 1.0, 1e-4).astype(np.float32)
    sw = jnp.asarray(base_sw)
    sd_i = float(y_sd[i])
    mu_i = float(y_mu[i])

    va_mj = va_sj = te_mj = te_sj = None
    for irls in range(max(1, irls_iters)):
      va_mj, va_sj, te_mj, te_sj, r_j = _fit_spectral_ard_fold(X_tr[i], y_tr[i], sw, X_va[i], X_te[i], steps=steps)
      if irls + 1 < irls_iters:
        r_raw = np.asarray(r_j) * sd_i
        cw = np.clip(1.0 / (1.0 + (r_raw / max(irls_scale, 1e-3)) ** 2), 0.08, 1.0)
        sw = jnp.asarray((base_sw * cw).astype(np.float32))

    oof_m[va_idx] = np.asarray(va_mj)[: len(va_idx)] * sd_i + mu_i
    oof_s[va_idx] = np.asarray(va_sj)[: len(va_idx)] * sd_i
    te_m += (np.asarray(te_mj) * sd_i + mu_i) / len(uniq)
    te_s += (np.asarray(te_sj) * sd_i) / len(uniq)
  return {"oof": oof_m, "test": te_m, "oof_std": oof_s, "test_std": te_s}


# ---------------------------------------------------------------------------
# Paradigm 8: DAETabMSemiSup (Swap-Noise Denoising Autoencoder + TabM-PLR)
# ---------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnames=("d_lat", "steps"))
def _fit_dae_fold(X_all: jnp.ndarray, key: jax.Array, d_lat: int = 96, steps: int = 140):
  n, d = X_all.shape
  k1, k2, k3, k4 = jax.random.split(key, 4)
  params = {
      "w1": jax.random.normal(k1, (d, 256), dtype=jnp.float32) * jnp.sqrt(2.0 / d),
      "b1": jnp.zeros((256,), dtype=jnp.float32),
      "w2": jax.random.normal(k2, (256, d_lat), dtype=jnp.float32) * jnp.sqrt(2.0 / 256.0),
      "b2": jnp.zeros((d_lat,), dtype=jnp.float32),
      "w3": jax.random.normal(k3, (d_lat, 256), dtype=jnp.float32) * jnp.sqrt(2.0 / d_lat),
      "b3": jnp.zeros((256,), dtype=jnp.float32),
      "w4": jax.random.normal(k4, (256, d), dtype=jnp.float32) * jnp.sqrt(1.0 / 256.0),
      "b4": jnp.zeros((d,), dtype=jnp.float32),
  }
  optim = optax.adamw(3.0e-3, weight_decay=1e-2)
  opt_st = optim.init(params)

  def encode(pr, x):
    h1 = jax.nn.silu(x @ pr["w1"] + pr["b1"])
    return jnp.tanh(h1 @ pr["w2"] + pr["b2"])

  def step_fn(carry, _):
    pr, st, k = carry
    k, ks1, ks2 = jax.random.split(k, 3)
    perm_rows = jax.random.randint(ks1, (n, d), 0, n)
    swapped = X_all[perm_rows, jnp.arange(d)[None, :]]
    mask = jax.random.bernoulli(ks2, 0.15, (n, d))
    x_corrupt = jnp.where(mask, swapped, X_all)

    def loss_fn(p):
      z = encode(p, x_corrupt)
      h3 = jax.nn.silu(z @ p["w3"] + p["b3"])
      x_hat = h3 @ p["w4"] + p["b4"]
      return jnp.mean((x_hat - X_all) ** 2)

    grads = jax.grad(loss_fn)(pr)
    upd, st = optim.update(grads, st, pr)
    return (optax.apply_updates(pr, upd), st, k), None

  (best_p, _, _), _ = jax.lax.scan(step_fn, (params, opt_st, k1), jnp.arange(steps))
  return encode(best_p, X_all)


def fit_predict_dae_tabm_semisup(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    X_dae_views: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    d_lat: int = 96,
    dae_steps: int = 140,
    n_heads: int = 16,
    d_hidden: int = 104,
    epochs: int = 72,
    swa_start: int = 44,
    huber_delta: float = 0.14,
    seed: int = 42,
) -> dict[str, np.ndarray]:
  """Learn transductive X-only swap-noise DAE embeddings per fold, then train TabM-PLR SWA."""
  views = X_dae_views if X_dae_views is not None else X_folds
  d_max = max(x[0].shape[1] for x in views)
  X_aug_folds = []
  for i in range(len(X_folds)):
    xtr_d, xva_d, xte_d = views[i]
    if xtr_d.shape[1] < d_max:
      pw = d_max - xtr_d.shape[1]
      xtr_d = np.pad(xtr_d, ((0, 0), (0, pw)))
      xva_d = np.pad(xva_d, ((0, 0), (0, pw)))
      xte_d = np.pad(xte_d, ((0, 0), (0, pw)))
    X_stack = jnp.asarray(np.vstack([xtr_d, xva_d, xte_d]), dtype=jnp.float32)
    Z_all = np.asarray(_fit_dae_fold(X_stack, jax.random.PRNGKey(seed * 17 + i), d_lat=d_lat, steps=dae_steps))
    n1, n2 = len(xtr_d), len(xva_d)
    xtr_f, xva_f, xte_f = X_folds[i]
    X_aug_folds.append((
        np.hstack([xtr_f, Z_all[:n1]]).astype(np.float32),
        np.hstack([xva_f, Z_all[n1 : n1 + n2]]).astype(np.float32),
        np.hstack([xte_f, Z_all[n1 + n2 :]]).astype(np.float32),
    ))
  return fit_predict_tabm_plr_swarm(
      X_aug_folds,
      y_tr_list,
      folds,
      n_heads=n_heads,
      d_hidden=d_hidden,
      epochs=epochs,
      swa_start=swa_start,
      huber_delta=huber_delta,
      seed=seed,
  )


# ---------------------------------------------------------------------------
# Paradigm 9: NAMPairwiseAttnTPU (Additive Fourier Towers + Pairwise Low-Rank)
# ---------------------------------------------------------------------------
def fit_predict_nam_pairwise_attn(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    n_heads: int = 16,
    n_basis: int = 6,
    rank: int = 24,
    d_hidden: int = 64,
    epochs: int = 72,
    swa_start: int = 44,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 3.5e-2,
    huber_delta: float = 0.14,
    seed: int = 42,
) -> dict[str, np.ndarray]:
  """Train Neural Additive Fourier Towers + Low-Rank Pairwise Interactions via `jax.vmap`."""
  X_tr, y_tr, m_tr, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  _, n_tr_max, d_in = X_tr.shape
  n_batches = max(1, (n_tr_max + batch_size - 1) // batch_size)
  padded_len = n_batches * batch_size

  def init_params(key: jax.Array):
    ks = jax.random.split(key, 9)
    return {
        "w_lin": jax.random.normal(ks[0], (n_heads, d_in)) * (0.15 / np.sqrt(d_in)),
        "freqs": jax.random.normal(ks[1], (d_in, n_basis)) * 0.35,
        "w_sin": jax.random.normal(ks[2], (n_heads, d_in, n_basis)) * (0.08 / np.sqrt(d_in * n_basis)),
        "w_cos": jax.random.normal(ks[3], (n_heads, d_in, n_basis)) * (0.08 / np.sqrt(d_in * n_basis)),
        "U": jax.random.normal(ks[4], (n_heads, d_in, rank)) * np.sqrt(1.0 / d_in),
        "V": jax.random.normal(ks[5], (n_heads, d_in, rank)) * np.sqrt(1.0 / d_in),
        "W_pair": jax.random.normal(ks[6], (n_heads, rank, d_hidden)) * np.sqrt(2.0 / rank),
        "b_pair": jnp.zeros((n_heads, d_hidden)),
        "W_out": jax.random.normal(ks[7], (n_heads, d_hidden)) * np.sqrt(1.0 / d_hidden),
        "bias": jnp.zeros((n_heads,)),
    }

  def forward(pr, x: jnp.ndarray, key: jax.Array, train: bool) -> jnp.ndarray:
    ang = 2.0 * jnp.pi * x[:, :, None] * pr["freqs"][None, :, :]
    add_y = (
        jnp.einsum("bd,kd->kb", x, pr["w_lin"])
        + jnp.einsum("bdf,kdf->kb", jnp.sin(ang), pr["w_sin"])
        + jnp.einsum("bdf,kdf->kb", jnp.cos(ang), pr["w_cos"])
    )
    u = jnp.einsum("bd,kdr->kbr", x, pr["U"])
    v = jnp.einsum("bd,kdr->kbr", x, pr["V"])
    z = jax.nn.silu(u * v)
    if train:
      keep = jax.random.bernoulli(key, 0.80, z.shape)
      z = jnp.where(keep, z / 0.80, 0.0)
    h = jax.nn.silu(jnp.einsum("kbr,krh->kbh", z, pr["W_pair"]) + pr["b_pair"][:, None, :])
    pair_y = jnp.einsum("kbh,kh->kb", h, pr["W_out"])
    return add_y + pair_y + pr["bias"][:, None]

  total_steps = epochs * n_batches
  sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=0.05)
  optim = optax.chain(optax.clip_by_global_norm(1.5), optax.adamw(sched, weight_decay=weight_decay))

  def run_fold(f_key, xtr_f, ytr_f, mtr_f, xva_f, xte_f, mu_f, sd_f):
    pr = init_params(f_key)
    st = optim.init(pr)
    delta_norm = huber_delta / jnp.maximum(sd_f, 1e-4)

    def step_batch(carry, xs):
      p, s, bkey = carry
      xb, yb, mb = xs

      def loss_fn(par):
        preds = forward(par, xb, bkey, True)
        h = _pseudo_huber(preds, yb[None, :], delta_norm)
        loss_h = jnp.sum(h * mb[None, :], axis=-1) / jnp.maximum(jnp.sum(mb), 1.0)
        return jnp.sum(loss_h)

      grads = jax.grad(loss_fn)(p)
      upd, s = optim.update(grads, s, p)
      return (optax.apply_updates(p, upd), s, bkey), None

    def epoch_step(carry, ep_idx):
      p, s, swa_p, swa_n, rkey = carry
      rkey, sk, bk = jax.random.split(rkey, 3)
      perm = jax.random.permutation(sk, n_tr_max)
      pad_extra = padded_len - n_tr_max
      if pad_extra > 0:
        perm = jnp.concatenate([perm, perm[:pad_extra]])
      xp = xtr_f[perm].reshape(n_batches, batch_size, d_in)
      yp = ytr_f[perm].reshape(n_batches, batch_size)
      mp = mtr_f[perm].reshape(n_batches, batch_size)
      if pad_extra > 0:
        mp = mp.reshape(-1).at[n_tr_max:].set(0.0).reshape(n_batches, batch_size)
      (p, s, _), _ = jax.lax.scan(step_batch, (p, s, bk), (xp, yp, mp))
      use_swa = jnp.where(ep_idx >= swa_start, 1.0, 0.0)
      swa_p = jax.tree_util.tree_map(lambda sa, cp: sa + use_swa * cp, swa_p, p)
      return (p, s, swa_p, swa_n + use_swa, rkey), None

    zeros = jax.tree_util.tree_map(jnp.zeros_like, pr)
    (fin_p, _, swa_p, swa_n, _), _ = jax.lax.scan(epoch_step, (pr, st, zeros, jnp.array(0.0), f_key), jnp.arange(epochs))
    avg_p = jax.tree_util.tree_map(lambda s_v, f_v: jnp.where(swa_n > 0.5, s_v / jnp.maximum(swa_n, 1.0), f_v), swa_p, fin_p)
    va_preds = forward(avg_p, xva_f, f_key, False) * sd_f + mu_f
    te_preds = forward(avg_p, xte_f, f_key, False) * sd_f + mu_f
    return jnp.mean(va_preds, axis=0), jnp.mean(te_preds, axis=0)

  f_keys = jax.random.split(jax.random.PRNGKey(seed), len(uniq))
  va_all, te_all = jax.jit(jax.vmap(run_fold))(f_keys, X_tr, y_tr, m_tr, X_va, X_te, y_mu, y_sd)
  va_np, te_np = np.asarray(va_all), np.asarray(te_all)
  oof = np.zeros(len(folds))
  for i, f_val in enumerate(uniq):
    va_idx = np.where(folds == f_val)[0]
    oof[va_idx] = va_np[i, : len(va_idx)]
  return {"oof": oof, "test": np.mean(te_np, axis=0)}


# ---------------------------------------------------------------------------
# Paradigm 10: PocketMoETPU (Balanced Soft-Gated Mixture of Residual Experts)
# ---------------------------------------------------------------------------
def fit_predict_pocket_moe_tpu(
    X_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr_list: list[np.ndarray],
    folds: np.ndarray,
    n_experts: int = 6,
    d_hidden: int = 72,
    epochs: int = 72,
    swa_start: int = 44,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 3.5e-2,
    huber_delta: float = 0.14,
    seed: int = 77,
) -> dict[str, np.ndarray]:
  """Train a soft-gated Mixture-of-Experts with load-balancing penalty on TPU."""
  X_tr, y_tr, m_tr, X_va, _, X_te, y_mu, y_sd = _prep_fold_arrays(X_folds, y_tr_list, folds)
  uniq = np.unique(folds)
  _, n_tr_max, d_in = X_tr.shape
  n_batches = max(1, (n_tr_max + batch_size - 1) // batch_size)
  padded_len = n_batches * batch_size

  def init_params(key: jax.Array):
    ks = jax.random.split(key, 6)
    return {
        "gate_w": jax.random.normal(ks[0], (d_in, n_experts)) * np.sqrt(1.0 / d_in),
        "gate_b": jnp.zeros((n_experts,)),
        "e_w1": jax.random.normal(ks[1], (n_experts, d_in, d_hidden)) * np.sqrt(2.0 / d_in),
        "e_b1": jnp.zeros((n_experts, d_hidden)),
        "e_w2": jax.random.normal(ks[2], (n_experts, d_hidden, d_hidden)) * np.sqrt(1.5 / d_hidden),
        "e_b2": jnp.zeros((n_experts, d_hidden)),
        "e_out": jax.random.normal(ks[3], (n_experts, d_hidden)) * np.sqrt(1.0 / d_hidden),
        "e_bias": jnp.zeros((n_experts,)),
    }

  def forward(pr, x: jnp.ndarray, key: jax.Array, train: bool) -> tuple[jnp.ndarray, jnp.ndarray]:
    probs = jax.nn.softmax(x @ pr["gate_w"] + pr["gate_b"], axis=-1)
    h1 = jax.nn.silu(jnp.einsum("bd,edh->ebh", x, pr["e_w1"]) + pr["e_b1"][:, None, :])
    if train:
      keep = jax.random.bernoulli(key, 0.80, h1.shape)
      h1 = jnp.where(keep, h1 / 0.80, 0.0)
    h2 = h1 + jax.nn.silu(jnp.einsum("ebh,ehk->ebk", h1, pr["e_w2"]) + pr["e_b2"][:, None, :])
    exp_out = jnp.einsum("ebh,eh->eb", h2, pr["e_out"]) + pr["e_bias"][:, None]
    return jnp.sum(probs.T * exp_out, axis=0), probs

  total_steps = epochs * n_batches
  sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=0.05)
  optim = optax.chain(optax.clip_by_global_norm(1.5), optax.adamw(sched, weight_decay=weight_decay))

  def run_fold(f_key, xtr_f, ytr_f, mtr_f, xva_f, xte_f, mu_f, sd_f):
    pr = init_params(f_key)
    st = optim.init(pr)
    delta_norm = huber_delta / jnp.maximum(sd_f, 1e-4)

    def step_batch(carry, xs):
      p, s, bkey = carry
      xb, yb, mb = xs

      def loss_fn(par):
        pred, probs = forward(par, xb, bkey, True)
        h = _pseudo_huber(pred, yb, delta_norm)
        loss_h = jnp.sum(h * mb) / jnp.maximum(jnp.sum(mb), 1.0)
        mean_p = jnp.sum(probs * mb[:, None], axis=0) / jnp.maximum(jnp.sum(mb), 1.0)
        bal_loss = 0.02 * jnp.sum((mean_p - 1.0 / n_experts) ** 2)
        return loss_h + bal_loss

      grads = jax.grad(loss_fn)(p)
      upd, s = optim.update(grads, s, p)
      return (optax.apply_updates(p, upd), s, bkey), None

    def epoch_step(carry, ep_idx):
      p, s, swa_p, swa_n, rkey = carry
      rkey, sk, bk = jax.random.split(rkey, 3)
      perm = jax.random.permutation(sk, n_tr_max)
      pad_extra = padded_len - n_tr_max
      if pad_extra > 0:
        perm = jnp.concatenate([perm, perm[:pad_extra]])
      xp = xtr_f[perm].reshape(n_batches, batch_size, d_in)
      yp = ytr_f[perm].reshape(n_batches, batch_size)
      mp = mtr_f[perm].reshape(n_batches, batch_size)
      if pad_extra > 0:
        mp = mp.reshape(-1).at[n_tr_max:].set(0.0).reshape(n_batches, batch_size)
      (p, s, _), _ = jax.lax.scan(step_batch, (p, s, bk), (xp, yp, mp))
      use_swa = jnp.where(ep_idx >= swa_start, 1.0, 0.0)
      swa_p = jax.tree_util.tree_map(lambda sa, cp: sa + use_swa * cp, swa_p, p)
      return (p, s, swa_p, swa_n + use_swa, rkey), None

    zeros = jax.tree_util.tree_map(jnp.zeros_like, pr)
    (fin_p, _, swa_p, swa_n, _), _ = jax.lax.scan(epoch_step, (pr, st, zeros, jnp.array(0.0), f_key), jnp.arange(epochs))
    avg_p = jax.tree_util.tree_map(lambda s_v, f_v: jnp.where(swa_n > 0.5, s_v / jnp.maximum(swa_n, 1.0), f_v), swa_p, fin_p)
    va_p, _ = forward(avg_p, xva_f, f_key, False)
    te_p, _ = forward(avg_p, xte_f, f_key, False)
    return va_p * sd_f + mu_f, te_p * sd_f + mu_f

  f_keys = jax.random.split(jax.random.PRNGKey(seed), len(uniq))
  va_all, te_all = jax.jit(jax.vmap(run_fold))(f_keys, X_tr, y_tr, m_tr, X_va, X_te, y_mu, y_sd)
  va_np, te_np = np.asarray(va_all), np.asarray(te_all)
  oof = np.zeros(len(folds))
  for i, f_val in enumerate(uniq):
    va_idx = np.where(folds == f_val)[0]
    oof[va_idx] = va_np[i, : len(va_idx)]
  return {"oof": oof, "test": np.mean(te_np, axis=0)}


# ---------------------------------------------------------------------------
# Paradigm 11: JointTailGuardES (Simplex Weights + Tail-Guard Radii CEM/ES)
# ---------------------------------------------------------------------------
def run_joint_tailguard_es_nested_cv(
    P_oof_raw: np.ndarray,
    P_test_raw: np.ndarray,
    anchor_oof: np.ndarray,
    anchor_test: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    is_unbounded_mask: np.ndarray,
    n_gens: int = 80,
    pop_size: int = 192,
    huber_delta: float = 0.12,
    max_std_ratio: float = 0.996,
    seed: int = 42,
) -> dict[str, Any]:
  """Jointly evolve non-negative simplex weights and per-model soft_tail_guard radii via TPU CEM."""
  N, M = P_oof_raw.shape
  uniq = np.unique(folds)
  nested_oof = np.zeros(N, dtype=float)
  nested_test = np.zeros(len(P_test_raw), dtype=float)
  unb_idx = np.where(is_unbounded_mask)[0]
  K_unb = len(unb_idx)
  g_dim = M + K_unb

  unb_mask_j = jnp.asarray(is_unbounded_mask.astype(np.float32))
  unb_map_np = np.zeros((M, max(1, K_unb)), dtype=np.float32)
  for col_k, m_idx in enumerate(unb_idx):
    unb_map_np[m_idx, col_k] = 1.0
  unb_map_j = jnp.asarray(unb_map_np)

  def _apply_radii(P: jnp.ndarray, anch: jnp.ndarray, log_r: jnp.ndarray) -> jnp.ndarray:
    if K_unb == 0:
      return P
    radii_k = jnp.clip(jnp.exp(log_r), 0.06, 0.45)
    radii_m = unb_map_j @ radii_k
    radii_safe = jnp.where(unb_mask_j > 0.5, radii_m, 1.0)
    guarded = anch[:, None] + radii_safe[None, :] * jnp.tanh((P - anch[:, None]) / radii_safe[None, :])
    return jnp.where(unb_mask_j[None, :] > 0.5, guarded, P)

  @jax.jit
  def _eval_pop(
      pop: jnp.ndarray,
      P_tr: jnp.ndarray,
      a_tr: jnp.ndarray,
      y_tr: jnp.ndarray,
      P_te: jnp.ndarray,
      a_te: jnp.ndarray,
      y_sd_target: float,
  ) -> jnp.ndarray:
    def _one(g):
      w = jax.nn.softmax(g[:M])
      log_r = g[M:]
      P_g_tr = _apply_radii(P_tr, a_tr, log_r)
      pred_tr = P_g_tr @ w
      rmse = jnp.sqrt(jnp.mean((y_tr - pred_tr) ** 2))
      r = jnp.abs(y_tr - pred_tr)
      huber = jnp.mean(jnp.where(r <= huber_delta, 0.5 * r * r, huber_delta * (r - 0.5 * huber_delta)))
      P_g_te = _apply_radii(P_te, a_te, log_r)
      te_sd = jnp.std(P_g_te @ w)
      var_pen = 0.25 * jnp.maximum(0.0, (te_sd / jnp.maximum(y_sd_target, 1e-4)) - max_std_ratio) ** 2
      l2_w = 0.0008 * jnp.sum(w * w)
      return -(rmse + 0.25 * huber + var_pen + l2_w)

    return jax.vmap(_one)(pop)

  @jax.jit
  def _predict_genome(g: jnp.ndarray, P: jnp.ndarray, anch: jnp.ndarray) -> jnp.ndarray:
    w = jax.nn.softmax(g[:M])
    return _apply_radii(P, anch, g[M:]) @ w

  rng = np.random.default_rng(seed)
  P_te_j = jnp.asarray(P_test_raw, dtype=jnp.float32)
  a_te_j = jnp.asarray(anchor_test, dtype=jnp.float32)
  learned_w = np.zeros(M, dtype=float)
  learned_radii = np.zeros(K_unb, dtype=float)
  gen_history = []

  for f in uniq:
    tr, va = folds != f, folds == f
    P_tr_j = jnp.asarray(P_oof_raw[tr], dtype=jnp.float32)
    a_tr_j = jnp.asarray(anchor_oof[tr], dtype=jnp.float32)
    y_tr_j = jnp.asarray(y_true[tr], dtype=jnp.float32)
    y_sd = float(np.std(y_true[tr]))

    mean_g = np.zeros(g_dim, dtype=np.float32)
    mean_g[M:] = np.log(0.16)
    std_g = np.full(g_dim, 0.85, dtype=np.float32)
    std_g[M:] = 0.40
    best_g = mean_g.copy()
    best_fit = -1e9

    for gen in range(n_gens):
      eps = rng.normal(0.0, 1.0, size=(pop_size, g_dim)).astype(np.float32)
      pop = mean_g[None, :] + std_g[None, :] * eps
      pop[0] = best_g
      fits = np.asarray(_eval_pop(jnp.asarray(pop), P_tr_j, a_tr_j, y_tr_j, P_te_j, a_te_j, y_sd))
      order = np.argsort(fits)[::-1]
      if fits[order[0]] > best_fit:
        best_fit = float(fits[order[0]])
        best_g = pop[order[0]].copy()
      if f == uniq[0]:
        gen_history.append({"generation": int(gen + 1), "fold": int(f), "best_loss": round(float(-best_fit), 6), "best_rmse": round(float(-best_fit), 6)})
      elites = pop[order[: max(12, pop_size // 6)]]
      mean_g = 0.65 * np.mean(elites, axis=0) + 0.35 * mean_g
      std_g = np.clip(0.65 * np.std(elites, axis=0) + 0.35 * std_g * 0.96, 0.03, 1.2)

    w_f = np.exp(best_g[:M] - np.max(best_g[:M]))
    w_f = w_f / np.sum(w_f)
    learned_w += w_f / len(uniq)
    if K_unb > 0:
      learned_radii += np.clip(np.exp(best_g[M:]), 0.06, 0.45) / len(uniq)
    g_j = jnp.asarray(best_g, dtype=jnp.float32)
    nested_oof[va] = np.asarray(_predict_genome(g_j, jnp.asarray(P_oof_raw[va], dtype=jnp.float32), jnp.asarray(anchor_oof[va], dtype=jnp.float32)))
    nested_test += np.asarray(_predict_genome(g_j, P_te_j, a_te_j)) / len(uniq)

  return {
      "oof": nested_oof,
      "test": nested_test,
      "cv_rmse": float(root_mean_squared_error(y_true, nested_oof)),
      "mean_weights": learned_w,
      "mean_radii": learned_radii,
      "gen_history": gen_history,
  }


# ---------------------------------------------------------------------------
# Paradigm 12: NSGA2ParetoMeta (Multi-Objective RMSE / Fold-Std / Tail Huber)
# ---------------------------------------------------------------------------
def run_nsga2_pareto_nested_cv(
    P_oof: np.ndarray,
    P_test: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    pop_size: int = 128,
    n_gens: int = 60,
    huber_delta: float = 0.12,
    seed: int = 42,
) -> dict[str, Any]:
  """Multi-objective NSGA-II on TPU optimizing (RMSE, Fold-Std Stability, Tail Huber Loss)."""
  N, M = P_oof.shape
  uniq = np.unique(folds)
  nested_oof = np.zeros(N, dtype=float)
  nested_test = np.zeros(len(P_test), dtype=float)

  @jax.jit
  def _eval_objectives(logits_pop: jnp.ndarray, P_tr: jnp.ndarray, y_tr: jnp.ndarray, tr_mask_folds: jnp.ndarray):
    def _one(g):
      w = jax.nn.softmax(g)
      pred = P_tr @ w
      err = y_tr - pred
      rmse = jnp.sqrt(jnp.mean(err * err))
      abs_e = jnp.abs(err)
      huber_tail = jnp.mean(jnp.where(abs_e <= huber_delta, 0.5 * err * err, huber_delta * (abs_e - 0.5 * huber_delta)))
      cnts = jnp.maximum(jnp.sum(tr_mask_folds, axis=1), 1.0)
      sub_rmses = jnp.sqrt(jnp.sum(tr_mask_folds * (err[None, :] ** 2), axis=1) / cnts)
      fold_sd = jnp.std(sub_rmses)
      return jnp.stack([rmse, fold_sd, huber_tail])

    return jax.vmap(_one)(logits_pop)

  def _nondominated_ranks(objs: np.ndarray) -> np.ndarray:
    P = len(objs)
    ranks = np.zeros(P, dtype=int)
    dom_mat = np.all(objs[:, None, :] <= objs[None, :, :], axis=-1) & np.any(objs[:, None, :] < objs[None, :, :], axis=-1)
    dom_counts = dom_mat.sum(axis=0)
    remaining = np.ones(P, dtype=bool)
    r = 0
    while np.any(remaining):
      cur_front = remaining & (dom_counts == 0)
      if not np.any(cur_front):
        ranks[remaining] = r
        break
      ranks[cur_front] = r
      remaining[cur_front] = False
      dom_counts = np.maximum(0, dom_counts - dom_mat[cur_front].sum(axis=0))
      r += 1
    return ranks

  rng = np.random.default_rng(seed)
  exported_front = []
  for f in uniq:
    tr, va = folds != f, folds == f
    P_tr_np = P_oof[tr]
    f_tr = folds[tr]
    uniq_sub = np.unique(f_tr)
    sub_masks = np.stack([(f_tr == sf).astype(np.float32) for sf in uniq_sub], axis=0)
    P_tr_j = jnp.asarray(P_tr_np, dtype=jnp.float32)
    y_tr_j = jnp.asarray(y_true[tr], dtype=jnp.float32)
    masks_j = jnp.asarray(sub_masks, dtype=jnp.float32)

    pop = rng.normal(0.0, 0.9, size=(pop_size, M)).astype(np.float32)
    pop[0] = 0.0
    if M > 1:
      single_rmses = np.array([root_mean_squared_error(y_true[tr], P_tr_np[:, m]) for m in range(M)])
      pop[1] = -25.0 * (single_rmses - np.min(single_rmses))

    for gen in range(n_gens):
      p1, p2 = rng.integers(0, pop_size, size=pop_size), rng.integers(0, pop_size, size=pop_size)
      children = np.where(rng.random((pop_size, M)) < 0.5, pop[p1], pop[p2])
      sigma = 0.35 * (1.0 - 0.7 * gen / max(1, n_gens - 1))
      children += rng.normal(0.0, sigma, size=(pop_size, M)).astype(np.float32)
      comb = np.vstack([pop, children])
      objs = np.asarray(_eval_objectives(jnp.asarray(comb), P_tr_j, y_tr_j, masks_j))
      ranks = _nondominated_ranks(objs)
      order = np.lexsort((objs[:, 0] + 0.1 * objs[:, 1], ranks))
      pop = comb[order[:pop_size]]
      if f == uniq[0] and gen == n_gens - 1:
        top_objs, top_ranks = objs[order[:pop_size]], ranks[order[:pop_size]]
        for idx_p in np.where(top_ranks == 0)[0][:24]:
          exported_front.append({
              "cv_rmse": round(float(top_objs[idx_p, 0]), 6),
              "fold_std": round(float(top_objs[idx_p, 1]), 6),
              "tail_huber": round(float(top_objs[idx_p, 2]), 6),
          })

    final_objs = np.asarray(_eval_objectives(jnp.asarray(pop), P_tr_j, y_tr_j, masks_j))
    front_idx = np.where(_nondominated_ranks(final_objs) == 0)[0]
    best_g = pop[front_idx[int(np.argmin(final_objs[front_idx, 0] + 0.05 * final_objs[front_idx, 1]))]]
    w_f = np.exp(best_g - np.max(best_g))
    w_f /= np.sum(w_f)
    nested_oof[va] = P_oof[va] @ w_f
    nested_test += (P_test @ w_f) / len(uniq)

  return {
      "oof": nested_oof,
      "test": nested_test,
      "cv_rmse": float(root_mean_squared_error(y_true, nested_oof)),
      "front": exported_front,
  }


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
      ("SpectralARDLOOKernel", fit_predict_spectral_ard_loo_kernel, {"steps": 45, "irls_iters": 1}),
      ("DAETabMSemiSup", fit_predict_dae_tabm_semisup, {"d_lat": 32, "dae_steps": 50, "epochs": 36, "swa_start": 20, "n_heads": 8, "d_hidden": 48}),
      ("NAMPairwiseAttn", fit_predict_nam_pairwise_attn, {"epochs": 36, "swa_start": 20, "n_heads": 8, "rank": 8, "d_hidden": 32}),
      ("PocketMoETPU", fit_predict_pocket_moe_tpu, {"epochs": 36, "swa_start": 20, "n_experts": 4, "d_hidden": 32}),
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
  n_m = P_oof.shape[1]
  tree_mask = np.zeros(n_m, dtype=int)
  lin_mask = np.zeros(n_m, dtype=int)
  tree_mask[1] = 1
  lin_mask[3] = 1
  lin_mask[4] = 1

  t0 = time.perf_counter()
  swarm = run_map_elites_meta_swarm(
      P_oof, y_all, folds, P_te,
      tree_mask=tree_mask, lin_mask=lin_mask, n_gens=30, batch_pop=96, huber_delta=20.0, seed=42,
  )
  dt_sw = time.perf_counter() - t0
  assert np.all(np.isfinite(swarm["oof"])) and np.all(np.isfinite(swarm["test"]))
  print(f"  {'MAPElitesMetaSwarm':24s} | CV RMSE: {swarm['cv_rmse']:.4f} (vs best single {best_single:.4f}) | Modes: {swarm['fold_modes']} | Time: {dt_sw:.2f}s")

  t0 = time.perf_counter()
  es_out = run_joint_tailguard_es_nested_cv(
      P_oof, P_te, results["NeuralObliviousForest"]["oof"], results["NeuralObliviousForest"]["test"],
      y_all, folds, is_unbounded_mask=lin_mask.astype(bool), n_gens=25, pop_size=64, huber_delta=20.0, seed=42,
  )
  assert np.all(np.isfinite(es_out["oof"])) and np.all(np.isfinite(es_out["test"]))
  print(f"  {'JointTailGuardES':24s} | CV RMSE: {es_out['cv_rmse']:.4f} | Time: {time.perf_counter() - t0:.2f}s")

  t0 = time.perf_counter()
  nsga_out = run_nsga2_pareto_nested_cv(P_oof, P_te, y_all, folds, pop_size=48, n_gens=20, huber_delta=20.0, seed=42)
  assert np.all(np.isfinite(nsga_out["oof"])) and np.all(np.isfinite(nsga_out["test"])) and len(nsga_out["front"]) >= 1
  print(f"  {'NSGA2ParetoMeta':24s} | CV RMSE: {nsga_out['cv_rmse']:.4f} | Front size: {len(nsga_out['front'])} | Time: {time.perf_counter() - t0:.2f}s")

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
