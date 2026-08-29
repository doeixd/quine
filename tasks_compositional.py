"""
Compositional operator worlds for QSPN v23.

The decisive question v23 is meant to answer:

    Do sparse, locally-learned experts become *reusable computational
    primitives*, such that composing them makes later tasks cheaper?

To test that we need tasks whose ground truth is literally a composition of
hidden primitives, with some compositions held out.

Hidden primitives (all act on a length-L vector of symbols in [0, 8)):

    A = rotate-left
    B = xor-mask   (elementwise xor with a fixed 3-bit mask)
    C = reverse
    D = increment  (mod 8)

A *program* is a left-to-right sequence of primitives, e.g. [A, B] means
"apply A, then apply B".

Episode encoding (a flat token stream, so any online next-symbol predictor
can be run on it unchanged):

    CUE(p0) CUE(p1) ... SEP x0 x1 ... x_{L-1} SEP y0 y1 ... y_{L-1}

The cue tokens name the program, so a *held-out* program like [A, D] is
identifiable at test time even though that pair never co-occurred in
training. The model is scored ONLY on the y positions.
"""

import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

# ------------------------------------------------------------------
# Vocabulary
# ------------------------------------------------------------------
N_DATA = 8                  # data symbols 0..7
CUE_BASE = N_DATA           # 8..11 -> cue tokens for A,B,C,D
N_PRIM = 4
SEP = CUE_BASE + N_PRIM     # 12
PAD = SEP + 1               # 13
N_SYMBOLS = PAD + 1         # 14

MAX_PROG = 3                # cue region is padded to this width
NOOP_EXPERT = N_PRIM        # expert slot 4 = identity, pads short programs

PRIM_NAMES = ['A', 'B', 'C', 'D']
XOR_MASK = np.array([1, 2, 4, 7], dtype=np.int32)


def _apply(prim: int, x: np.ndarray) -> np.ndarray:
    """Apply one hidden primitive to a symbol vector."""
    if prim == 0:                                  # A: rotate-left
        return np.roll(x, -1)
    if prim == 1:                                  # B: xor-mask
        return np.bitwise_xor(x, XOR_MASK[:len(x)]) % N_DATA
    if prim == 2:                                  # C: reverse
        return x[::-1].copy()
    if prim == 3:                                  # D: increment
        return (x + 1) % N_DATA
    raise ValueError(prim)


def apply_program(program: Tuple[int, ...], x: np.ndarray) -> np.ndarray:
    for p in program:
        x = _apply(p, x)
    return x


def program_name(program: Tuple[int, ...]) -> str:
    return '.'.join(PRIM_NAMES[p] for p in program)


# ------------------------------------------------------------------
# Program splits
# ------------------------------------------------------------------
# Seen during training: all 4 singles, 6 of the 12 ordered pairs, and 4
# triples. The triples matter: without them, depth-3 computation is never
# exercised, which is harmless under fixed depth (every program consumes
# all compute steps) but silently breaks variable-depth models, whose
# held-out triples would then demand a depth never run in training.
TRAIN_PROGRAMS: List[Tuple[int, ...]] = [
    (0,), (1,), (2,), (3,),
    (0, 1), (1, 0), (2, 3), (0, 2), (1, 2), (3, 1),
    (0, 1, 2), (1, 0, 3), (2, 3, 0), (3, 2, 1),
]

# Never seen during training. Every primitive in them IS seen, so a model
# that has learned reusable primitives should need far fewer examples here.
HELDOUT_PAIRS: List[Tuple[int, ...]] = [
    (0, 3), (1, 3), (3, 0), (2, 0), (2, 1), (3, 2),
]

HELDOUT_TRIPLES: List[Tuple[int, ...]] = [
    (2, 0, 1), (0, 1, 0), (1, 2, 3), (3, 0, 2),
]


@dataclass
class Stream:
    """
    A batch of fixed-length episodes.

    Episodes are the learning unit: working memory is reset at the start of
    each one and gradient flows through it, so a model can actually learn to
    hold `x` until the output slots arrive. Episodes remain strictly
    sequential and are each seen once -- this is still online learning, just
    with the episode rather than the token as the step.
    """
    name: str
    inputs: jnp.ndarray        # [n_ep, L, N_SYMBOLS] one-hot, token[t]
    targets: jnp.ndarray       # [n_ep, L, N_SYMBOLS] one-hot, token[t+1]
    mask: jnp.ndarray          # [n_ep, L] 1.0 on scored (output-slot) positions
    task_id: jnp.ndarray       # [n_ep] int, index of the program in `programs`
    forced_idx: jnp.ndarray    # [n_ep, MAX_PROG] ground-truth operator per
                               # compute step: primitive p -> expert p, with
                               # trailing steps set to the no-op expert.
                               # Used only by the supervised-routing probe.
    programs: List[Tuple[int, ...]]
    n_episodes: int


def episode_length(slot_len: int = 4) -> int:
    """Fixed token length of an episode (cue region is padded to MAX_PROG)."""
    return MAX_PROG + 1 + slot_len + 1 + slot_len


def _episode(program: Tuple[int, ...], x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (tokens, scored) for one fixed-length episode."""
    y = apply_program(program, x)
    cues = [CUE_BASE + p for p in program]
    cues = [PAD] * (MAX_PROG - len(cues)) + cues        # right-aligned cues
    toks = cues + [SEP] + list(x) + [SEP] + list(y)
    scored = [0] * (MAX_PROG + 1 + len(x) + 1) + [1] * len(y)
    return np.array(toks, dtype=np.int32), np.array(scored, dtype=np.float32)


def make_stream(
    programs: List[Tuple[int, ...]],
    n_episodes: int,
    seed: int = 0,
    slot_len: int = 4,
    interleave: bool = True,
) -> Stream:
    """
    Build `n_episodes` episodes drawn from `programs`.

    interleave=True  -> programs are shuffled together (tests interference)
    interleave=False -> episodes are grouped by program, in order
                        (tests sequential task acquisition / reuse)
    """
    rng = np.random.RandomState(seed)

    if interleave:
        order = rng.randint(0, len(programs), size=n_episodes)
    else:
        per = int(np.ceil(n_episodes / len(programs)))
        order = np.concatenate([np.full(per, i) for i in range(len(programs))])[:n_episodes]

    toks, scored, tid = [], [], []
    for ep in range(n_episodes):
        pi = int(order[ep])
        x = rng.randint(0, N_DATA, size=slot_len)
        t, s = _episode(programs[pi], x)
        toks.append(t)
        scored.append(s)
        tid.append(pi)

    toks = np.stack(toks)          # [n_ep, L]
    scored = np.stack(scored)

    forced = np.full((n_episodes, MAX_PROG), NOOP_EXPERT, dtype=np.int32)
    for ep in range(n_episodes):
        prog = programs[int(order[ep])]
        forced[ep, :len(prog)] = np.array(prog, dtype=np.int32)

    inputs = jax.nn.one_hot(jnp.asarray(toks[:, :-1]), N_SYMBOLS)
    targets = jax.nn.one_hot(jnp.asarray(toks[:, 1:]), N_SYMBOLS)
    mask = jnp.asarray(scored[:, 1:])
    task_id = jnp.asarray(np.array(tid, dtype=np.int32))

    return Stream(
        name='+'.join(program_name(p) for p in programs[:4]) + ('...' if len(programs) > 4 else ''),
        inputs=inputs, targets=targets, mask=mask, task_id=task_id,
        forced_idx=jnp.asarray(forced),
        programs=list(programs), n_episodes=n_episodes,
    )


if __name__ == '__main__':
    s = make_stream(TRAIN_PROGRAMS, 8, seed=0)
    print('vocab', N_SYMBOLS, 'stream len', s.inputs.shape, 'scored', float(s.mask.sum()))
    x = np.array([1, 2, 3, 4])
    for p in TRAIN_PROGRAMS[:6]:
        print(program_name(p), x, '->', apply_program(p, x))
