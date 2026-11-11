"""Tangent operands (directional derivatives) and per-row random keys in ``integrate``."""
import jax
import jax.numpy as jnp
import numpy as np

from SFI import TrajectoryCollection
from SFI.integrate import integrate, stream
from SFI.integrate.integrand import ExprOperand, Integrand, Term, TimeOperand
from SFI.integrate.timeops import normal_probe
from SFI.statefunc import make_basis, make_interactor

N, d, T = 6, 2, 30


def _setup():
    nb = np.array([[(i - 1) % N, (i + 1) % N] for i in range(N)], np.int32).reshape(-1)
    ex = {"r/indptr": jnp.asarray(np.arange(0, 2 * N + 1, 2, dtype=np.int32)), "r/indices": jnp.asarray(nb)}
    coup = make_interactor(lambda Xk: jnp.tanh(Xk[1] - Xk[0])[:, None] * (1 + Xk[0][0] ** 2), dim=d, rank=1, K=2,
                           n_features=1)
    B = make_basis(lambda x: jnp.sin(x)[:, None], dim=d, rank=1, n_features=1) & coup.dispatch_pairs_from_extras(
        indptr_key="r/indptr", indices_key="r/indices")
    X = np.random.default_rng(0).standard_normal((T, N, d)).astype(np.float32)
    return B, ex, X, TrajectoryCollection.from_arrays(X=X, dt=0.1, extras_global=ex)


def _jac(B, ex, x):
    return np.asarray(jax.jacfwd(lambda xx: B(xx, extras=ex))(jnp.asarray(x)))  # (i, o, a, j, m)


def test_tangent_operand_is_the_jacobian_contraction():
    B, ex, X, coll = _setup()
    prog = Integrand(exprs=[ExprOperand(B, x=stream("X"), tx=stream("dX"), alias="J")],
                     times=[TimeOperand(stream("dX"), alias="u")], terms=[Term(eq="ina,in->ia", ops=("J", "u"))])
    ref = sum(np.einsum("inajm,jm,in->a", _jac(B, ex, X[t]), X[t + 1] - X[t], X[t + 1] - X[t]) for t in range(T - 1))
    for batch in (True, False):
        val = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, batch=batch))
        np.testing.assert_allclose(val, ref, rtol=1e-5)


def test_velocity_tangent():
    vb = make_basis(lambda x, v: (x * v ** 2)[:, None], dim=d, rank=1, n_features=1, needs_v=True)
    _, _, X, coll = _setup()
    from SFI.integrate.timeops import velocity

    prog = Integrand(exprs=[ExprOperand(vb, x=stream("X"), v=velocity("dX", "dt"), tv=stream("X"), alias="J")],
                     terms=[Term(eq="ina->ia", ops=("J",))])
    val = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False))
    v = (X[1:] - X[:-1]) / 0.1
    ref = np.sum(X[:-1] * 2 * v * X[:-1])
    np.testing.assert_allclose(val.sum(), ref, rtol=1e-4)


def test_seeded_probes_are_reproducible_chunk_invariant_and_unbiased():
    B, ex, X, coll = _setup()
    prog = Integrand(exprs=[ExprOperand(B, x=stream("X"), tx=normal_probe("X"), alias="Jz")],
                     times=[TimeOperand(normal_probe("X"), alias="z")], terms=[Term(eq="ina,in->ia", ops=("Jz", "z"))])
    a = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=3))
    b = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=3, chunk_target_bytes=20000))
    c = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=4))
    e = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=3, batch=False))
    np.testing.assert_allclose(a, b, rtol=1e-5)
    np.testing.assert_allclose(a, e, rtol=1e-5)
    assert np.abs(a - c).max() > 1e-3
    # Hutchinson: E[z . J z] = tr J, averaged over many seeds
    tr = sum(np.einsum("inain->a", _jac(B, ex, X[t])) for t in range(T - 1))
    est = np.mean([np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=s)) for s in range(40)], 0)
    np.testing.assert_allclose(est, tr, rtol=0.05)


def test_independent_probe_indices():
    _, _, _, coll = _setup()
    prog = Integrand(times=[TimeOperand(normal_probe("X", index=0), alias="z0"),
                            TimeOperand(normal_probe("X", index=1), alias="z1")],
                     terms=[Term(eq="in,in->i", ops=("z0", "z1"))])
    val = float(np.sum(integrate(coll, prog, reduce="sum", weight_by_dt=False, seed=0)))
    n = (T - 1) * N * d
    assert abs(val) < 4 * np.sqrt(n)  # independent: mean 0, sd sqrt(n)


def test_second_tangents_are_the_hessian_contraction():
    B, ex, X, coll = _setup()
    t1, t2 = stream("dX"), stream("X")
    prog = Integrand(exprs=[ExprOperand(B, x=stream("X"), tx=t1, tx2=t2, alias="H12"),
                            ExprOperand(B, x=stream("X"), tx=t1, tx2=t1, alias="H11")],
                     terms=[Term(eq="ina->ia", ops=("H12",)), Term(eq="ina->ia", ops=("H11",), scale=10.0)])
    hess = jax.jacfwd(jax.jacfwd(lambda xx: B(xx, extras=ex)))
    ref = 0.0
    for t in range(T - 1):
        H = np.asarray(hess(jnp.asarray(X[t])))  # (i, o, a, j, m, k, l)
        u, x = X[t + 1] - X[t], X[t]
        ref = ref + np.einsum("ioajmkl,jm,kl->a", H, u, x) + 10.0 * np.einsum("ioajmkl,jm,kl->a", H, u, u)
    for batch in (True, False):
        val = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False, batch=batch))
        np.testing.assert_allclose(val, ref, rtol=1e-4)


def test_mixed_position_velocity_second_tangent():
    vb = make_basis(lambda x, v: (x ** 2 * v ** 2)[:, None], dim=d, rank=1, n_features=1, needs_v=True)
    _, _, X, coll = _setup()
    from SFI.integrate.timeops import velocity

    prog = Integrand(exprs=[ExprOperand(vb, x=stream("X"), v=velocity("dX", "dt"), tv=stream("X"), tx2=stream("X"),
                                        alias="H")], terms=[Term(eq="ina->ia", ops=("H",))])
    val = np.asarray(integrate(coll, prog, reduce="sum", weight_by_dt=False)).sum()
    v = (X[1:] - X[:-1]) / 0.1
    x = X[:-1]
    ref = np.sum(4.0 * x * v * x * x)          # d/dx [d/dv (x^2 v^2) . x] . x = 4 x v x x
    np.testing.assert_allclose(val, ref, rtol=1e-4)


def test_integrate_rows_batched_matches_per_row_path():
    """integrate_rows through the jitted batched runtime gives the per-row path's rows and weights (masks, a pair
    basis with probes, both particle reductions, several datasets with weights)."""
    from SFI.integrate.api import integrate_rows

    B, ex, X, _ = _setup()
    mask = np.random.default_rng(3).random(X.shape[:2]) > 0.15
    coll = TrajectoryCollection.from_arrays(X=X, dt=0.1, extras_global=ex, mask=mask)
    coll = coll.concat([TrajectoryCollection.from_arrays(X=X[::-1].copy(), dt=0.2, extras_global=ex)],
                       weights=np.array([1.0, 2.5]))
    prog = Integrand(exprs=[ExprOperand(B, x=stream("X"), tx=normal_probe("X"), alias="Jz")],
                     times=[TimeOperand(normal_probe("X"), alias="z")], terms=[Term(eq="ina,in->ia", ops=("Jz", "z"))])
    for rop in (True, False):
        a = integrate_rows(coll, prog, reduce_over_particles=rop, return_weights=True, batch=True, seed=5)
        b = integrate_rows(coll, prog, reduce_over_particles=rop, return_weights=True, batch=False, seed=5)
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k][0], b[k][0])
            np.testing.assert_allclose(np.asarray(a[k][1]), np.asarray(b[k][1]), rtol=2e-5, atol=1e-6)
            np.testing.assert_allclose(np.asarray(a[k][2]), np.asarray(b[k][2]), rtol=1e-6)
    tot = sum(np.asarray(Y).sum(axis=0) for _, Y, _ in integrate_rows(coll, prog, return_weights=True, seed=5).values())
    np.testing.assert_allclose(tot, np.asarray(integrate(coll, prog, reduce="sum", seed=5)), rtol=2e-5, atol=1e-5)
