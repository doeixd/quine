# ============================================================
# QSPN v23 - Compositional Sparse Experts
# ============================================================
# The step v18 -> v23:
#
#   v18: expert is a function          f_i(x) -> y
#   v23: expert is a state OPERATOR    f_i(z, x) -> z'
#
# and the router gets to choose AGAIN after each transformation, so a
# single observation is processed by a short *program* of operators:
#
#   z1 = f_{i1}(z0, x)
#   z2 = f_{i2}(z1, x)
#   z3 = f_{i3}(z2, x)
#   y  = W_decode @ z3
#
# Design notes (see analysis/v23_design_notes.md):
#
# * CREDIT ASSIGNMENT. Local Hebbian credit does not survive a 3-deep
#   chain, so v23 backprops through the (short) unrolled program. It
#   keeps v18's fast/slow consolidation by *scaling* each expert's
#   update by its own learning rate, so the "many things depend on this
#   operator -> it becomes stable" dynamic is preserved.
#
# * CONSOLIDATION BY DIVERSITY, NOT COUNT. usage is not raw activation.
#   An operator used 1000x within one task consolidates far less than one
#   used across 20 tasks.
#
# * MDL PRESSURE. Routing to a fresh (low-usage) operator carries an
#   explicit cost, so the learner prefers composing known operators over
#   inventing new ones.
#
# * REAL GENESIS. Most experts start dormant and cost nothing. Persistent
#   surprise activates one; long disuse without consolidation returns it
#   to the pool. Effective capacity actually changes over a lifetime.
# ============================================================

import jax
import jax.numpy as jnp
from jax import random, jit, lax
from functools import partial
from typing import NamedTuple


# ============================================================
# CONFIGURATION
# ============================================================

class Config(NamedTuple):
    """Static configuration. All fields are JAX-static under jit."""

    # ---- dimensions ----
    n_symbols: int = 14         # vocabulary (data + cues + separator + pad)
    n_state: int = 32           # operator latent width
    d_ctrl: int = 8             # program-controller embedding width

    # ---- operator library ----
    n_experts: int = 128        # total slots (most start dormant)
    n_alive_init: int = 16      # live at birth
    active_k: int = 2           # operators per computational step
    compute_steps: int = 3      # program length per observation

    # ---- learning ----
    lr_base: float = 0.005      # operator / decoder base rate (Adam)
    lr_router: float = 0.005
    beta1: float = 0.9
    beta2: float = 0.999
    consolidation_alpha: float = 0.5   # lr_i = lr_base / (1 + alpha * diversity_i)

    # ---- routing pressure ----
    load_balance: float = 0.02  # anti-collapse (top-1/2 routing needs this)
    new_expert_penalty: float = 0.05   # MDL: prefer known operators
    reuse_tau: float = 5.0      # usage scale at which an expert reads "known"
    gumbel_scale: float = 0.5   # exploration noise on router scores (annealed)
    gumbel_anneal: float = 3e-5

    # ---- state ----
    state_decay: float = 0.5    # carry-over of latent between observations

    # ---- genesis / pruning ----
    surprise_threshold: float = 1.5
    surprise_decay: float = 0.99
    maintain_every: int = 200
    prune_usage: float = 0.5
    min_age: float = 2000.0

    # ---- misc ----
    n_task_buckets: int = 32    # diversity is counted over hashed task ids
    eps: float = 1e-6


# ============================================================
# PARAMETERS (differentiable) AND STATE (statistics)
# ============================================================

class Params(NamedTuple):
    W_route: jnp.ndarray     # [n_experts, d_query]
    W_state: jnp.ndarray     # [n_experts, n_state, n_state]   operator A_i
    W_input: jnp.ndarray     # [n_experts, n_state, n_symbols] operator B_i
    b_op: jnp.ndarray        # [n_experts, n_state]
    E_ctrl: jnp.ndarray      # [n_experts, d_ctrl]  operator identity embedding
    W_decode: jnp.ndarray    # [n_symbols, n_state]
    b_decode: jnp.ndarray    # [n_symbols]


class State(NamedTuple):
    latent: jnp.ndarray          # [n_state]        fast working memory
    usage: jnp.ndarray           # [n_experts]      EMA activation mass
    task_seen: jnp.ndarray       # [n_experts, n_task_buckets]  reuse across tasks
    alive: jnp.ndarray           # [n_experts]      1.0 live, 0.0 dormant
    age: jnp.ndarray             # [n_experts]      steps since activation
    surprise_ema: jnp.ndarray    # scalar
    err_mu: jnp.ndarray          # scalar   running mean prediction error
    err_var: jnp.ndarray         # scalar   running variance
    n_created: jnp.ndarray       # scalar   operators activated over lifetime
    n_pruned: jnp.ndarray        # scalar
    t: jnp.ndarray               # scalar   step counter
    key: jnp.ndarray


def d_query(cfg: Config) -> int:
    """Router sees: input, working memory, which step we're on, what ran last."""
    return cfg.n_symbols + cfg.n_state + cfg.compute_steps + cfg.d_ctrl


# ============================================================
# INITIALIZATION
# ============================================================

def init(key, cfg: Config):
    k1, k2, k3, k4, k5, k6 = random.split(key, 6)
    n, s = cfg.n_experts, cfg.n_state

    params = Params(
        W_route=random.normal(k1, (n, d_query(cfg))) * 0.1,
        # Operators start near identity: a fresh operator is a no-op it can
        # then specialize away from, rather than random noise.
        W_state=(jnp.eye(s)[None, :, :].repeat(n, axis=0)
                 + random.normal(k2, (n, s, s)) * 0.05),
        W_input=random.normal(k3, (n, s, cfg.n_symbols)) * 0.2,
        b_op=jnp.zeros((n, s)),
        E_ctrl=random.normal(k4, (n, cfg.d_ctrl)) * 0.1,
        W_decode=random.normal(k5, (cfg.n_symbols, s)) * 0.1,
        b_decode=jnp.zeros((cfg.n_symbols,)),
    )

    alive = (jnp.arange(n) < cfg.n_alive_init).astype(jnp.float32)

    state = State(
        latent=jnp.zeros((s,)),
        usage=jnp.zeros((n,)),
        task_seen=jnp.zeros((n, cfg.n_task_buckets)),
        alive=alive,
        age=jnp.zeros((n,)),
        surprise_ema=jnp.array(0.0),
        err_mu=jnp.array(0.0),
        err_var=jnp.array(1.0),
        n_created=jnp.array(float(cfg.n_alive_init)),
        n_pruned=jnp.array(0.0),
        t=jnp.array(0.0),
        key=k6,
    )
    return params, state


# ============================================================
# ROUTING
# ============================================================

def route(params, alive, query, noise, cfg: Config):
    """
    Sparse routing over live operators.

    Returns (idx [k], gates [k], probs [n_experts]).

    Gates are the renormalized softmax mass of the winners, so gradient
    reaches the router through the selected operators (Switch-style). The
    Gumbel noise is exploration only and is annealed to zero; dormant slots
    are masked out entirely.
    """
    scores = params.W_route @ query + noise
    scores = jnp.where(alive > 0.5, scores, -1e9)

    probs = jax.nn.softmax(scores)
    top, idx = lax.top_k(scores, cfg.active_k)
    gates = jax.nn.softmax(top)
    return idx, gates, probs


def apply_operator(params, idx, gates, z, x, cfg: Config):
    """z' = sum_i gate_i * tanh(A_i z + B_i x + b_i)"""
    A = jnp.take(params.W_state, idx, axis=0)    # [k, s, s]
    B = jnp.take(params.W_input, idx, axis=0)    # [k, s, n_symbols]
    b = jnp.take(params.b_op, idx, axis=0)       # [k, s]

    cand = jnp.tanh(A @ z + B @ x + b)           # [k, s]
    return jnp.sum(gates[:, None] * cand, axis=0)


# ============================================================
# FORWARD: run a short program of operators
# ============================================================

def forward(params, state: State, x, noise, cfg: Config):
    """
    Execute `compute_steps` routed operator applications.

    Returns logits and a trace: (indices, gates, per-step router probs).
    """
    z = state.latent
    ctrl = jnp.zeros((cfg.d_ctrl,))

    all_idx, all_gates, all_probs = [], [], []

    for s in range(cfg.compute_steps):
        step_oh = jax.nn.one_hot(s, cfg.compute_steps)
        query = jnp.concatenate([x, z, step_oh, ctrl])
        query = query / (jnp.linalg.norm(query) + cfg.eps)

        idx, gates, probs = route(params, state.alive, query, noise[s], cfg)
        z = apply_operator(params, idx, gates, z, x, cfg)

        # program/controller state: what did we just run?
        ctrl = jnp.sum(gates[:, None] * jnp.take(params.E_ctrl, idx, axis=0), axis=0)

        all_idx.append(idx)
        all_gates.append(gates)
        all_probs.append(probs)

    logits = params.W_decode @ z + params.b_decode
    trace = (jnp.stack(all_idx), jnp.stack(all_gates), jnp.stack(all_probs))
    return logits, z, trace


# ============================================================
# LOSS
# ============================================================

def episode_loss(params, state: State, ep, noise, cfg: Config):
    """
    Run one whole episode and accumulate loss on the scored positions.

    Working memory starts at zero and is carried across tokens *within* the
    episode, and gradient flows through that carry -- otherwise nothing can
    learn to hold the operand until the output slots arrive.
    """
    xs, ys, mask = ep
    L = xs.shape[0]

    def body(carry, inp):
        z, t = carry
        x, y, mk, nz = inp
        st = state._replace(latent=z)
        logits, z_new, trace = forward(params, st, x, nz, cfg)

        logp = jax.nn.log_softmax(logits)
        ce = -jnp.sum(y * logp) * mk
        correct = (jnp.argmax(logits) == jnp.argmax(y)).astype(jnp.float32)

        idx, gates, probs = trace

        # ---- load balance: without this, top-2 routing collapses onto the
        # few operators that happened to win early and the rest never learn.
        frac = jnp.zeros((cfg.n_experts,))
        for s in range(cfg.compute_steps):
            frac = frac.at[idx[s]].add(gates[s])
        n_live = jnp.maximum(state.alive.sum(), 1.0)
        lb = n_live * jnp.sum((frac / cfg.compute_steps) * probs.mean(axis=0))

        # ---- MDL pressure: routing to an operator with little accumulated
        # usage costs something, so composing known operators is preferred
        # over inventing a new specialist.
        novelty = jnp.exp(-jnp.take(state.usage, idx) / cfg.reuse_tau)
        mdl = jnp.sum(gates * novelty) / cfg.compute_steps

        z_next = jnp.tanh(cfg.state_decay * z + (1 - cfg.state_decay) * z_new)
        aux = (ce, correct * mk, cfg.load_balance * lb + cfg.new_expert_penalty * mdl,
               idx, gates)
        return (z_next, t + 1), aux

    noise_seq = noise.reshape(L, cfg.compute_steps, cfg.n_experts)
    (z_end, _), aux = lax.scan(
        body, (jnp.zeros((cfg.n_state,)), 0), (xs, ys, mask, noise_seq)
    )
    ce_all, corr_all, reg_all, idx_all, gate_all = aux

    n_scored = jnp.maximum(mask.sum(), 1.0)
    total = ce_all.sum() / n_scored + reg_all.mean()
    return total, (ce_all.sum() / n_scored, corr_all.sum() / n_scored,
                   idx_all, gate_all, z_end)


# ============================================================
# TRAINING STEP
# ============================================================

def _expert_lr(state: State, cfg: Config):
    """
    Fast/slow consolidation, keyed on *task diversity* rather than raw
    activation count. An operator many different tasks depend on becomes
    hard to move.
    """
    diversity = jnp.sum(state.task_seen > 0.1, axis=1).astype(jnp.float32)
    return cfg.lr_base / (1.0 + cfg.consolidation_alpha * diversity)


def train_step(carry, batch, cfg: Config):
    """One online episode: predict throughout -> learn once -> update stats."""
    params, mom, state = carry
    xs, ys, mask, task_id = batch
    L = xs.shape[0]

    key, k_noise = random.split(state.key)
    scale = cfg.gumbel_scale * jnp.exp(-cfg.gumbel_anneal * state.t)
    noise = random.gumbel(k_noise, (L, cfg.compute_steps, cfg.n_experts)) * scale

    (total, (ce, acc, idx_all, gate_all, z_end)), grads = jax.value_and_grad(
        episode_loss, has_aux=True
    )((params), state, (xs, ys, mask), noise, cfg)

    # ---------------- Adam, then consolidation as an update multiplier ----
    # Consolidation must not fight Adam's per-parameter scaling, so the
    # fast/slow factor is applied to the finished update: an operator many
    # tasks depend on still moves, just proportionally less.
    m1, m2 = mom
    b1, b2 = cfg.beta1, cfg.beta2
    tt = state.t + 1.0
    m1 = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m1, grads)
    m2 = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, m2, grads)
    mhat = jax.tree.map(lambda m: m / (1 - b1 ** tt), m1)
    vhat = jax.tree.map(lambda v: v / (1 - b2 ** tt), m2)
    upd = jax.tree.map(lambda m, v: m / (jnp.sqrt(v) + 1e-8), mhat, vhat)
    new_mom = (m1, m2)

    lr_i = _expert_lr(state, cfg)                       # [n_experts]
    alive = state.alive[:, None]                        # dormant slots frozen

    params = Params(
        W_route=params.W_route - cfg.lr_router * upd.W_route * alive,
        W_state=params.W_state - (lr_i[:, None, None] * upd.W_state
                                  * alive[:, :, None]),
        W_input=params.W_input - (lr_i[:, None, None] * upd.W_input
                                  * alive[:, :, None]),
        b_op=params.b_op - lr_i[:, None] * upd.b_op * alive,
        E_ctrl=params.E_ctrl - cfg.lr_router * upd.E_ctrl * alive,
        W_decode=params.W_decode - cfg.lr_base * upd.W_decode,
        b_decode=params.b_decode - cfg.lr_base * upd.b_decode,
    )

    # ---------------- statistics ----------------
    # usage/diversity are accumulated over every routing decision made
    # anywhere in the episode.
    usage = state.usage * 0.999
    task_seen = state.task_seen * 0.999
    bucket = jnp.mod(task_id, cfg.n_task_buckets)
    flat_idx = idx_all.reshape(-1)
    flat_gate = gate_all.reshape(-1) / L
    usage = usage.at[flat_idx].add(flat_gate)
    task_seen = task_seen.at[flat_idx, bucket].add(flat_gate)

    # ---------------- surprise ----------------
    err = ce
    err_mu = 0.99 * state.err_mu + 0.01 * err
    err_var = 0.99 * state.err_var + 0.01 * (err - err_mu) ** 2
    surprise = (err - err_mu) / (jnp.sqrt(err_var) + cfg.eps)
    surprise_ema = cfg.surprise_decay * state.surprise_ema + (1 - cfg.surprise_decay) * surprise

    state = state._replace(
        usage=usage, task_seen=task_seen,
        age=state.age + state.alive,
        surprise_ema=surprise_ema, err_mu=err_mu, err_var=err_var,
        t=state.t + 1.0, key=key,
    )

    # ---------------- genesis / pruning ----------------
    params, state = lax.cond(
        jnp.mod(state.t, cfg.maintain_every) == 0,
        lambda ps: maintain(ps[0], ps[1], cfg),
        lambda ps: ps,
        (params, state),
    )

    return (params, new_mom, state), (ce, acc, task_id, idx_all)


# ============================================================
# GENESIS AND PRUNING
# ============================================================

def maintain(params, state: State, cfg: Config):
    """
    Structural change. Persistent surprise that existing compositions are
    not resolving -> wake a dormant operator. Long disuse without
    consolidation -> return one to the pool.
    """
    key, k_new = random.split(state.key)

    # ---- genesis ----
    room = state.alive.sum() < cfg.n_experts
    want = (state.surprise_ema > cfg.surprise_threshold) & room
    slot = jnp.argmin(state.alive)             # first dormant slot

    s = cfg.n_state
    kA, kB, kR, kE = random.split(k_new, 4)
    fresh_A = jnp.eye(s) + random.normal(kA, (s, s)) * 0.05
    fresh_B = random.normal(kB, (s, cfg.n_symbols)) * 0.2
    fresh_R = random.normal(kR, (d_query(cfg),)) * 0.1
    fresh_E = random.normal(kE, (cfg.d_ctrl,)) * 0.1

    def _set(arr, slot, val, do):
        old = arr[slot]
        return arr.at[slot].set(jnp.where(do, val, old))

    params = params._replace(
        W_state=_set(params.W_state, slot, fresh_A, want),
        W_input=_set(params.W_input, slot, fresh_B, want),
        b_op=_set(params.b_op, slot, jnp.zeros((s,)), want),
        W_route=_set(params.W_route, slot, fresh_R, want),
        E_ctrl=_set(params.E_ctrl, slot, fresh_E, want),
    )

    alive = state.alive.at[slot].set(jnp.where(want, 1.0, state.alive[slot]))
    age = state.age.at[slot].set(jnp.where(want, 0.0, state.age[slot]))
    usage = state.usage.at[slot].set(jnp.where(want, 0.0, state.usage[slot]))

    # waking an operator discharges the surprise that triggered it
    surprise_ema = jnp.where(want, 0.0, state.surprise_ema)

    # ---- pruning ----
    diversity = jnp.sum(state.task_seen > 0.1, axis=1)
    stale = ((alive > 0.5)
             & (usage < cfg.prune_usage)
             & (age > cfg.min_age)
             & (diversity < 2))
    # never prune below the initial live floor
    keep_floor = alive.sum() - stale.sum() >= cfg.n_alive_init
    stale = stale & keep_floor

    alive = jnp.where(stale, 0.0, alive)

    state = state._replace(
        alive=alive, age=age, usage=usage, surprise_ema=surprise_ema,
        n_created=state.n_created + want.astype(jnp.float32),
        n_pruned=state.n_pruned + stale.sum().astype(jnp.float32),
        key=key,
    )
    return params, state


# ============================================================
# RUNNERS
# ============================================================

@partial(jit, static_argnums=(4,))
def run_stream(params, state, batches, mom, cfg: Config):
    """
    Online pass over a sequence of episodes, learning as it goes.

    batches: (inputs [N,L,V], targets [N,L,V], mask [N,L], task_id [N])
    Returns (params, state, momentum, (ce, acc, task_id, indices) per episode).
    """
    def body(carry, b):
        return train_step(carry, b, cfg)

    (params, mom, state), out = lax.scan(body, (params, mom, state), batches)
    return params, state, mom, out


def zero_momentum(params):
    """Adam moment estimates (m1, m2)."""
    return (jax.tree.map(jnp.zeros_like, params),
            jax.tree.map(jnp.zeros_like, params))


@partial(jit, static_argnums=(3,))
def eval_stream(params, state, batches, cfg: Config):
    """Frozen evaluation: no parameter updates, no exploration noise."""
    def body(_, b):
        xs, ys, mask, task_id = b
        noise = jnp.zeros((xs.shape[0] * cfg.compute_steps * cfg.n_experts,))
        _, (ce, acc, idx_all, _, _) = episode_loss(
            params, state, (xs, ys, mask), noise, cfg
        )
        return None, (ce, acc, task_id, idx_all)

    _, out = lax.scan(body, None, batches)
    return out


def param_count(cfg: Config) -> int:
    n, s, v = cfg.n_experts, cfg.n_state, cfg.n_symbols
    return (n * d_query(cfg) + n * s * s + n * s * v + n * s
            + n * cfg.d_ctrl + v * s + v)
