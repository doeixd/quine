"""
QSPN v23 compositional benchmark.

The question this benchmark exists to answer:

    Do sparse, locally-learned experts become reusable computational
    primitives, and does composing them make LATER tasks cheaper?

Final accuracy alone cannot answer that, so the headline numbers here are
about *cost* and *reuse*, not just performance.

Phases
------
1. PRIMITIVES     train on singles + 6 seen pairs (interleaved)
2. TRANSFER       for each held-out program, measure examples-to-criterion
                  starting from the trained model, one program at a time
3. ZERO-SHOT      frozen accuracy on held-out programs before any adaptation
4. INTERFERENCE   re-measure the training programs after transfer
5. TRAJECTORIES   dump the routing programs each task actually uses

Controls
--------
v23            compute_steps=3, the compositional model
v23-1step      compute_steps=1, parameter-matched by widening the expert
               pool. This is THE control: same machinery, same budget, no
               composition. If v23 only wins because it has more compute or
               more parameters, this control wins too.
v18            the existing sparse-expert model, run unchanged as a
               reference point. Note it learns from a purely local one-step
               rule, so it cannot carry the operand across the episode; it
               is a floor, not a fair rival.
"""

import argparse
import json
import time
import numpy as np
import jax
import jax.numpy as jnp

import qspn_v23 as v23
import tasks_compositional as T


CRITERION = 0.80          # scored-token accuracy defining "acquired"
CRIT_WINDOW = 200         # episodes in the running-accuracy window


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def batches(stream: T.Stream):
    return (stream.inputs, stream.targets, stream.mask, stream.task_id,
            stream.forced_idx)


def running(acc, w=CRIT_WINDOW):
    if len(acc) < w:
        return np.array([acc.mean()])
    c = np.cumsum(np.insert(acc, 0, 0.0))
    return (c[w:] - c[:-w]) / w


def examples_to_criterion(acc, crit=CRITERION, w=CRIT_WINDOW):
    """Episodes until running accuracy first reaches criterion (None if never)."""
    r = running(acc, w)
    hit = np.where(r >= crit)[0]
    return int(hit[0] + w) if len(hit) else None


def match_params(target: int, base: v23.Config, **over) -> v23.Config:
    """Widen the expert pool until parameter count matches `target`."""
    best, best_gap = None, None
    for n in range(8, 1025, 4):
        cfg = base._replace(n_experts=n, n_alive_init=min(base.n_alive_init, n), **over)
        gap = abs(v23.param_count(cfg) - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = cfg, gap
    return best


# ------------------------------------------------------------------
# routing analysis
# ------------------------------------------------------------------

def trajectories(idx, task_id, programs, top=3):
    """
    Most common operator programs per task.

    idx: [n_ep, L, compute_steps, k] routed operator indices
    Only the output-slot region matters, but we summarize the whole episode's
    dominant (step -> operator) signature.
    """
    out = {}
    idx = np.asarray(idx)
    task_id = np.asarray(task_id)
    for pi, prog in enumerate(programs):
        sel = idx[task_id == pi]
        if len(sel) == 0:
            continue
        # signature: for each compute step, the operator used most often
        # across the episode's tokens (top-1 gate slot only)
        sigs = {}
        for ep in sel[-500:]:
            per_step = ep[:, :, 0]                       # [L, steps]
            sig = tuple(int(np.bincount(per_step[:, s]).argmax())
                        for s in range(per_step.shape[1]))
            sigs[sig] = sigs.get(sig, 0) + 1
        ranked = sorted(sigs.items(), key=lambda kv: -kv[1])[:top]
        out[T.program_name(prog)] = [
            {'program': list(s), 'count': c} for s, c in ranked
        ]
    return out


def operator_consistency(model, programs, n_ep=120, seed=31):
    """
    Does an operator play the same functional role wherever it is invoked?

    For every live expert, collect its realized effect dz = f_i(z,x) - z at
    each invocation, group those by compute position and by task, and take
    the mean cosine similarity between group means.

    position_consistency ~ 1 -> the operator does the same thing at step 1,
                               2 and 3: role follows STATE (primitive-like)
    position_consistency ~ 0 -> its role depends on where in the pipeline it
                               sits: role follows DEPTH (layer-like)

    High reuse + low consistency == "same expert ID, different effective
    role", which is exactly the failure mode reuse counts cannot see.
    """
    import qspn_v23 as v23
    cfg = model.cfg
    per_pos, per_task = {}, {}

    for pi, prog in enumerate(programs):
        s = T.make_stream([prog], n_ep, seed=seed)
        for e in range(n_ep):
            idx, delta = v23.probe_episode(model.params, model.state,
                                           s.inputs[e], cfg, s.forced_idx[e],
                                           s.mask[e])
            idx = np.asarray(idx)
            delta = np.asarray(delta)
            for step in range(cfg.compute_steps):
                for tok in range(idx.shape[0]):
                    i = int(idx[tok, step])
                    d = delta[tok, step]
                    n = np.linalg.norm(d)
                    if n < 1e-6:
                        continue
                    d = d / n
                    per_pos.setdefault((i, step), []).append(d)
                    per_task.setdefault((i, pi), []).append(d)

    def _consistency(groups, keyfn):
        by_expert = {}
        for (i, g), vs in groups.items():
            if len(vs) >= 5:
                by_expert.setdefault(i, {})[g] = np.mean(vs, axis=0)
        scores = {}
        for i, gs in by_expert.items():
            if len(gs) < 2:
                continue
            ks = sorted(gs)
            sims = []
            for a in range(len(ks)):
                for b in range(a + 1, len(ks)):
                    u, v = gs[ks[a]], gs[ks[b]]
                    sims.append(float(u @ v / (np.linalg.norm(u) *
                                               np.linalg.norm(v) + 1e-9)))
            scores[i] = float(np.mean(sims))
        return scores

    pos = _consistency(per_pos, None)
    tsk = _consistency(per_task, None)
    return {
        'position_consistency_mean': float(np.mean(list(pos.values()))) if pos else None,
        'task_consistency_mean': float(np.mean(list(tsk.values()))) if tsk else None,
        'per_expert_position': {str(k): round(v, 3) for k, v in sorted(pos.items())},
        'n_experts_probed': len(pos),
    }


def reuse_stats(traj):
    """How much operator vocabulary is shared across tasks?"""
    tops = {k: tuple(v[0]['program']) for k, v in traj.items() if v}
    ops = [set(p) for p in tops.values()]
    if len(ops) < 2:
        return {}
    union = set().union(*ops)
    total = sum(len(o) for o in ops)
    return {
        'distinct_operators_used': len(union),
        'mean_operators_per_task': total / len(ops),
        'reuse_ratio': total / max(len(union), 1),   # >1 means sharing
        'distinct_programs': len(set(tops.values())),
        'n_tasks': len(tops),
    }


# ------------------------------------------------------------------
# model wrappers
# ------------------------------------------------------------------

class V23Model:
    def __init__(self, name, cfg, seed=0):
        self.name = name
        self.cfg = cfg
        self.params, self.state = v23.init(jax.random.PRNGKey(seed), cfg)
        self.mom = v23.zero_momentum(self.params)

    @property
    def n_params(self):
        return v23.param_count(self.cfg)

    def train(self, stream):
        self.params, self.state, self.mom, out = v23.run_stream(
            self.params, self.state, batches(stream), self.mom, self.cfg
        )
        ce, acc, tid, idx = [np.asarray(o) for o in out]
        return dict(ce=ce, acc=acc, task_id=tid, idx=idx)

    def evaluate(self, stream):
        out = v23.eval_stream(self.params, self.state, batches(stream), self.cfg)
        ce, acc, tid, idx = [np.asarray(o) for o in out]
        return dict(ce=ce, acc=acc, task_id=tid, idx=idx)

    def snapshot(self):
        return (self.params, self.state, self.mom)

    def restore(self, snap):
        self.params, self.state, self.mom = snap


class V18Model:
    """
    v18 run unchanged on the same episodes.

    v18 predicts one token at a time with a purely local update and no
    gradient across tokens, so it is reported as a reference floor.
    """
    def __init__(self, name, seed=0, n_experts=128):
        import qspn_v18 as v18
        self.v18 = v18
        self.name = name
        self.cfg = v18.Config(n_symbols=T.N_SYMBOLS, n_state=32,
                              d_model=T.N_SYMBOLS + 32, n_experts=n_experts)
        self.state = v18.init(jax.random.PRNGKey(seed), self.cfg)

    @property
    def n_params(self):
        c = self.cfg
        return c.n_experts * c.d_model + c.n_experts * (c.n_symbols + c.n_state)

    def _flat(self, stream):
        n, L, V = stream.inputs.shape
        return (stream.inputs.reshape(n * L, V),
                stream.targets.reshape(n * L, V),
                np.asarray(stream.mask).reshape(n * L),
                np.repeat(np.asarray(stream.task_id), L))

    def _scanned(self, learn):
        v18, cfg = self.v18, self.cfg

        def body(st, b):
            x, y = b
            pred, _, _, _, _ = v18.forward(st, x, cfg)
            correct = (jnp.argmax(pred) == jnp.argmax(y)).astype(jnp.float32)
            ce = -jnp.sum(y * jax.nn.log_softmax(pred))
            if learn:
                st, _ = v18.step(st, x, y, cfg)
            return st, (ce, correct)

        return jax.jit(lambda st, xs, ys: jax.lax.scan(body, st, (xs, ys)))

    def _per_episode(self, stream, out, mask):
        ce, acc = [np.asarray(o) for o in out]
        L = stream.inputs.shape[1]
        m = mask.reshape(-1, L)
        denom = np.maximum(m.sum(1), 1)
        return dict(ce=(ce.reshape(-1, L) * m).sum(1) / denom,
                    acc=(acc.reshape(-1, L) * m).sum(1) / denom,
                    task_id=np.asarray(stream.task_id), idx=None)

    def train(self, stream):
        xs, ys, mask, _ = self._flat(stream)
        self.state, out = self._scanned(True)(self.state, xs, ys)
        return self._per_episode(stream, out, mask)

    def evaluate(self, stream):
        xs, ys, mask, _ = self._flat(stream)
        _, out = self._scanned(False)(self.state, xs, ys)
        return self._per_episode(stream, out, mask)

    def snapshot(self):
        return self.state

    def restore(self, snap):
        self.state = snap


# ------------------------------------------------------------------
# benchmark
# ------------------------------------------------------------------

def run_model(model, args, log):
    res = {'model': model.name, 'n_params': int(model.n_params)}
    t0 = time.time()

    # ---------------- phase 1: learn the primitives ----------------
    # With --target-acc, train in chunks until the model REACHES a given
    # training accuracy rather than a fixed episode budget. Matched-episode
    # comparison penalises the deeper model purely for being slower to
    # optimise; matched-accuracy asks the architectural question instead.
    if args.target_acc:
        chunks, seen = [], 0
        for c in range(args.max_chunks):
            part = T.make_stream(T.TRAIN_PROGRAMS, args.chunk, seed=100 + c)
            o = model.train(part)
            chunks.append(o)
            seen += args.chunk
            cur = o['acc'][-CRIT_WINDOW:].mean()
            log(f"    chunk {c}: episodes={seen} acc={cur:.3f}")
            if cur >= args.target_acc:
                break
        tr = {k: (np.concatenate([c[k] for c in chunks])
                  if chunks[0][k] is not None else None)
              for k in ('ce', 'acc', 'task_id', 'idx')}
        train = T.make_stream(T.TRAIN_PROGRAMS, args.chunk, seed=100)
        res['episodes_used'] = seen
    else:
        train = T.make_stream(T.TRAIN_PROGRAMS, args.train_episodes, seed=1)
        tr = model.train(train)
        res['episodes_used'] = args.train_episodes
    r = running(tr['acc'])
    res['phase1'] = {
        'final_acc': float(tr['acc'][-CRIT_WINDOW:].mean()),
        'cumulative_loss': float(tr['ce'].sum()),
        'episodes_to_criterion': examples_to_criterion(tr['acc']),
        'curve': [float(x) for x in r[::max(1, len(r) // 20)]],
    }
    if tr['idx'] is not None:
        traj = trajectories(tr['idx'], tr['task_id'], train.programs)
        res['phase1']['trajectories'] = traj
        res['phase1']['reuse'] = reuse_stats(traj)
    if isinstance(model, V23Model):
        res['phase1']['operator_identity'] = operator_consistency(
            model, train.programs)
        oi = res['phase1']['operator_identity']
        # position-consistency is undefined for a 1-step model: there is
        # only one position, so there are no pairs to compare.
        fmt = lambda v: f"{v:.3f}" if v is not None else 'n/a'
        log(f"  operator identity: position-consistency="
            f"{fmt(oi['position_consistency_mean'])} "
            f"task-consistency={fmt(oi['task_consistency_mean'])}")
    log(f"  phase1 final={res['phase1']['final_acc']:.3f} "
        f"to-criterion={res['phase1']['episodes_to_criterion']}")

    if hasattr(model, 'state') and hasattr(model.state, 'alive'):
        res['phase1']['alive_experts'] = int(model.state.alive.sum())
        res['phase1']['operators_created'] = int(model.state.n_created)
        res['phase1']['operators_pruned'] = int(model.state.n_pruned)

    after_train = model.snapshot()

    # ---------------- phase 3: zero-shot on held-out ----------------
    zs = {}
    for prog in T.HELDOUT_PAIRS + T.HELDOUT_TRIPLES:
        s = T.make_stream([prog], 200, seed=7)
        zs[T.program_name(prog)] = float(model.evaluate(s)['acc'].mean())
    res['zero_shot'] = zs
    res['zero_shot_mean'] = float(np.mean(list(zs.values())))
    log(f"  zero-shot mean={res['zero_shot_mean']:.3f}")

    # ---------------- phase 2: transfer cost per held-out program ----
    # Each held-out program is learned from the SAME post-training
    # checkpoint, so the programs do not help each other and the number
    # is a clean per-task acquisition cost.
    transfer = {}
    for prog in T.HELDOUT_PAIRS + T.HELDOUT_TRIPLES:
        model.restore(after_train)
        s = T.make_stream([prog], args.transfer_episodes, seed=11)
        o = model.train(s)
        transfer[T.program_name(prog)] = {
            'episodes_to_criterion': examples_to_criterion(o['acc']),
            'final_acc': float(o['acc'][-CRIT_WINDOW:].mean()),
            'cumulative_loss': float(o['ce'].sum()),
        }
        log(f"    transfer {T.program_name(prog):<8} "
            f"to-criterion={transfer[T.program_name(prog)]['episodes_to_criterion']} "
            f"final={transfer[T.program_name(prog)]['final_acc']:.3f}")
    res['transfer'] = transfer

    # ---------------- scratch baseline: same program, fresh model ----
    # Without this, "transfer is cheap" could just mean "the task is easy".
    scratch = {}
    for prog in (T.HELDOUT_PAIRS + T.HELDOUT_TRIPLES)[:args.n_scratch]:
        fresh = model.__class__(model.name, model.cfg) if isinstance(model, V23Model) \
            else V18Model(model.name)
        s = T.make_stream([prog], args.transfer_episodes, seed=11)
        o = fresh.train(s)
        scratch[T.program_name(prog)] = {
            'episodes_to_criterion': examples_to_criterion(o['acc']),
            'final_acc': float(o['acc'][-CRIT_WINDOW:].mean()),
        }
        log(f"    scratch  {T.program_name(prog):<8} "
            f"to-criterion={scratch[T.program_name(prog)]['episodes_to_criterion']} "
            f"final={scratch[T.program_name(prog)]['final_acc']:.3f}")
    res['scratch'] = scratch

    # ---------------- phase 4: interference ----------------
    model.restore(after_train)
    before = model.evaluate(T.make_stream(T.TRAIN_PROGRAMS, 500, seed=21))['acc'].mean()
    s = T.make_stream(T.HELDOUT_PAIRS, args.transfer_episodes, seed=13)
    model.train(s)
    after = model.evaluate(T.make_stream(T.TRAIN_PROGRAMS, 500, seed=21))['acc'].mean()
    res['interference'] = {
        'train_acc_before': float(before),
        'train_acc_after_learning_heldout': float(after),
        'forgetting': float(before - after),
    }
    log(f"  interference: {before:.3f} -> {after:.3f} "
        f"(forgetting {before - after:+.3f})")

    res['wall_seconds'] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-episodes', type=int, default=100000)
    ap.add_argument('--transfer-episodes', type=int, default=6000)
    ap.add_argument('--n-scratch', type=int, default=3)
    ap.add_argument('--models', default='v23,v23-1step,v18')
    ap.add_argument('--target-acc', type=float, default=None,
                    help='train to this accuracy instead of a fixed budget')
    ap.add_argument('--chunk', type=int, default=25000)
    ap.add_argument('--max-chunks', type=int, default=16)
    ap.add_argument('--out', default='analysis/v23_benchmark.json')
    args = ap.parse_args()

    def log(m):
        print(m, flush=True)

    base = v23.Config(n_symbols=T.N_SYMBOLS)
    target = v23.param_count(base)

    builders = {
        'v23': lambda: V23Model('v23', base),
        # parameter-matched, composition removed
        'v23-1step': lambda: V23Model(
            'v23-1step', match_params(target, base, compute_steps=1)),
        'v18': lambda: V18Model('v18'),
        # v23b: no step index (so operator choice must follow from latent
        # state, not pipeline position) + plateau-based genesis.
        'v23b': lambda: V23Model('v23b', base._replace(
            use_step_index=False, genesis_mode='plateau')),
        'v23b-1step': lambda: V23Model('v23b-1step', match_params(
            target, base._replace(use_step_index=False,
                                  genesis_mode='plateau'), compute_steps=1)),
        # Supervised-program diagnostic: routing is given, so this isolates
        # whether the operator class can represent the composition at all.
        'v23-forced': lambda: V23Model('v23-forced', base._replace(
            forced_routing=True, use_step_index=False)),
        # Forced only on output positions: the router still handles reading
        # cues and loading the operand, so experts are asked to be
        # primitives and nothing else.
        'v23-forced-out': lambda: V23Model('v23-forced-out', base._replace(
            forced_routing=True, forced_scope='output', use_step_index=False)),
        # Scaffold then withdraw: correct routing early, decaying to none.
        # Does the forced solution survive the router taking over?
        # Variable program length: destroys "step N" as a stable category.
        'v23-varlen': lambda: V23Model('v23-varlen', base._replace(
            variable_steps=True, use_step_index=False,
            genesis_mode='plateau')),
        # Same, with genesis disabled. Plateau genesis fires on every
        # maintenance check while the residual is high and flat, which
        # injects fresh operators into a converged solution and collapses
        # it. This isolates the variable-length question from that.
        'v23-varlen-nogen': lambda: V23Model('v23-varlen-nogen', base._replace(
            variable_steps=True, use_step_index=False)),
        'v23-anneal': lambda: V23Model('v23-anneal', base._replace(
            forced_routing=True, forced_scope='output', use_step_index=False,
            force_anneal=3e-5)),
    }

    results = []
    for name in args.models.split(','):
        name = name.strip()
        if name not in builders:
            raise SystemExit(f'unknown model {name}')
        model = builders[name]()
        log(f'=== {name} ({model.n_params} params) ===')
        results.append(run_model(model, args, log))

    with open(args.out, 'w') as f:
        json.dump({'config': vars(args), 'results': results}, f, indent=2)
    log(f'\nwrote {args.out}')

    # ---- summary table ----
    log('\n' + '=' * 74)
    log(f"{'model':<12}{'episodes':>10}{'train':>8}{'zero-shot':>11}"
        f"{'transfer':>10}{'scratch':>9}{'forget':>9}{'pos-cons':>10}")
    log('-' * 84)
    for r in results:
        tr = [v['episodes_to_criterion'] for v in r['transfer'].values()]
        sc = [v['episodes_to_criterion'] for v in r['scratch'].values()]
        f_ = lambda xs: (f"{np.mean([x for x in xs if x is not None]):.0f}"
                         if any(x is not None for x in xs) else 'never')
        oi = r['phase1'].get('operator_identity') or {}
        pc = oi.get('position_consistency_mean')
        log(f"{r['model']:<12}{r.get('episodes_used', 0):>10}"
            f"{r['phase1']['final_acc']:>8.3f}{r['zero_shot_mean']:>11.3f}"
            f"{f_(tr):>10}{f_(sc):>9}"
            f"{r['interference']['forgetting']:>9.3f}"
            f"{(f'{pc:.3f}' if pc is not None else '-'):>10}")
    log('=' * 74)
    log('transfer/scratch = mean episodes to 80% on a held-out program,')
    log('starting from the trained model vs. from scratch. Lower is better;')
    log('transfer << scratch is the compositional-reuse result.')


if __name__ == '__main__':
    main()
