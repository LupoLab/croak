r"""Evaluate a trace objective and its gradient with the delay axis split over threads.

The full forward model (:class:`croak.focal.FocalMixture`) is one batched array
program over delays, focal nodes and depth nodes. A GPU runs such a program in
parallel. JAX's CPU backend threads its FFTs and runs most of the rest on one
thread, so a large retrieval keeps about two cores busy whatever the processor
has. This module supplies the parallelism from outside the compiled program.

The model trace of a block of delays does not depend on the other delays, so the
trace is a concatenation of independent blocks,
:math:`T(u) = [\,T_1(u)\,|\,\dots\,|\,T_P(u)\,]`. Everything that couples the
delays (the gain per frequency, the re-centring on the delay marginal, the
penalties) sits in a cheap function :math:`s(T, u)` of the complete trace. The
gradient of the objective :math:`f(u) = s(T(u), u)` is then

.. math::

    \frac{\partial f}{\partial u} = \frac{\partial s}{\partial u}
        + \sum_{b=1}^{P} J_b^{\mathsf T}\,
          \Bigl(\frac{\partial s}{\partial T}\Bigr)_b ,
    \qquad J_b = \frac{\partial T_b}{\partial u},

which :func:`blocked_value_and_grad` evaluates in two passes: every block's trace
on its own thread, then :math:`s` and its two partial gradients, then every
block's pullback :math:`J_b^{\mathsf T}(\cdot)` on its own thread. The result is
the objective and gradient of the single program up to rounding. Compiled JAX
functions release Python's global interpreter lock while they run, which is what
lets plain threads do this.

The split does not apply to the reduced smearing kernel
(:class:`croak.smearing.SmearingKernel`): it convolves the trace along the delay
axis before the model is complete, so its blocks are not independent.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import Executor

import jax
import jax.numpy as jnp

__all__ = ["AUTO_MIN_ELEMENTS", "blocked_value_and_grad", "resolve_threads"]

#: Smallest batched array of the full model (complex elements: delays x focal
#: nodes x frequencies x depth nodes) at which the automatic choice splits the
#: delays. Below it a retrieval takes seconds and compiling two programs per
#: block costs more than the threads return. Measured with complete fits of 100
#: to 200 evaluations on an Apple M5 Max (18 cores), 2026-12-09: 0.4 s as one
#: program against 0.9 s split at 4e4 elements, 3.0 against 2.9 s at 6e5, 18.4
#: against 11.1 s at 6e6 and 54.6 against 25.4 s at 2e7. The result does not
#: depend on the choice, only the run time.
AUTO_MIN_ELEMENTS = 1_000_000

#: ``u -> trace block`` of shape ``(Nomega, Ndelay_block)``.
BlockModel = Callable[[jnp.ndarray], jnp.ndarray]
#: ``(trace, u) -> (total, aux)``: the objective given the complete trace.
Score = Callable[[jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]
#: ``u -> ((total, aux), gradient)``, as ``jax.value_and_grad(..., has_aux=True)``.
ValueAndGrad = Callable[
    [jnp.ndarray], tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]
]


def resolve_threads(
    threads: int | None, n_delays: int, *, focal_elements: int, smearing: bool
) -> int:
    """Return the number of delay blocks, one thread each, for a retrieval.

    Parameters
    ----------
    threads : int or None
        The request: a positive number of threads, or ``None`` to choose. The
        automatic choice is every logical core available to the process when
        the full model is large (``focal_elements`` of at least
        :data:`AUTO_MIN_ELEMENTS`) and JAX runs on a CPU, and ``1`` otherwise:
        on a GPU the single program is already parallel, and a small model
        loses more to compiling the blocks than it gains.
    n_delays : int
        Number of delays of the trace (at least 1). A block holds at least one
        delay, so the result never exceeds it.
    focal_elements : int
        Size of the batched array of the full model: delays x focal nodes x
        frequencies x depth nodes. ``0`` for a model without a focal mixture.
        Only the automatic choice reads it.
    smearing : bool
        Whether the model carries the reduced smearing kernel.

    Returns
    -------
    int
        Number of blocks, between 1 and ``n_delays``. ``1`` means the single
        compiled program.

    Raises
    ------
    ValueError
        If more than one thread is requested with the reduced smearing kernel,
        whose convolution along the delay axis couples the blocks.

    Examples
    --------
    >>> resolve_threads(4, 480, focal_elements=10**8, smearing=False)
    4
    >>> resolve_threads(4, 3, focal_elements=10**8, smearing=False)
    3
    >>> resolve_threads(None, 480, focal_elements=0, smearing=True)
    1
    """
    if threads is None:
        if focal_elements < AUTO_MIN_ELEMENTS or jax.default_backend() != "cpu":
            return 1
        # process_cpu_count() honours an affinity mask or a container limit.
        return min(os.process_cpu_count() or 1, n_delays)
    if threads > 1 and smearing:
        raise ValueError(
            f"threads={threads} cannot be used with the reduced smearing kernel: "
            "it convolves the trace along the delay axis, so blocks of delays "
            "are not independent; use threads=1 (or None)"
        )
    return min(threads, n_delays)


def blocked_value_and_grad(
    block_models: Sequence[BlockModel], score: Score, pool: Executor
) -> ValueAndGrad:
    r"""Build the objective and its gradient from independent blocks of the trace.

    The objective is ``score(trace(u), u)`` with ``trace(u)`` the blocks of
    ``block_models`` side by side along the delay axis. See the module docstring
    for the two-pass evaluation.

    Parameters
    ----------
    block_models : sequence of callable
        ``block_models[b](u)`` returns the block's trace, shape
        ``(Nomega, Ndelay_b)``, in the order of the delay axis. JAX-traceable.
    score : callable
        ``score(trace, u) -> (total, aux)`` with scalar ``total`` (the value
        that is differentiated) and auxiliary ``aux``. JAX-traceable.
    pool : concurrent.futures.Executor
        Runs the blocks; a thread pool with one worker per block. The caller
        owns it and shuts it down.

    Returns
    -------
    callable
        ``value_and_grad(u) -> ((total, aux), gradient)``, the contract of
        ``jax.jit(jax.value_and_grad(objective, has_aux=True))``.

    Examples
    --------
    >>> from concurrent.futures import ThreadPoolExecutor
    >>> import jax.numpy as jnp
    >>> blocks = [lambda u: jnp.outer(u, u[:2]), lambda u: jnp.outer(u, u[2:])]
    >>> score = lambda trace, u: (jnp.sum(trace**2) + jnp.sum(u), jnp.max(trace))
    >>> with ThreadPoolExecutor(2) as pool:
    ...     value_and_grad = blocked_value_and_grad(blocks, score, pool)
    ...     (total, aux), grad = value_and_grad(jnp.array([1.0, 2.0, 3.0]))
    >>> float(total), float(aux)
    (202.0, 9.0)
    >>> [float(g) for g in grad]
    [57.0, 113.0, 169.0]
    """
    forwards = [jax.jit(model) for model in block_models]
    # J_b^T t_bar as the gradient of <t_bar, T_b(u)> at fixed t_bar. The block's
    # trace is computed again inside this program: the intermediates of pass 1
    # cannot be handed from one compiled call to another. That makes the two
    # passes about 1.5 times the arithmetic of the single program, which the
    # threads repay several times over.
    pullbacks = [
        jax.jit(jax.grad(lambda u, t_bar, model=model: jnp.sum(t_bar * model(u))))
        for model in block_models
    ]
    score_and_grads = jax.jit(jax.value_and_grad(score, argnums=(0, 1), has_aux=True))

    def value_and_grad(
        u: jnp.ndarray,
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
        parts = list(pool.map(lambda forward: forward(u), forwards))
        (total, aux), (t_bar, grad) = score_and_grads(jnp.concatenate(parts, axis=1), u)
        # Slice the cotangent here, on the calling thread, so that the workers
        # only run compiled code (which does not hold the interpreter lock).
        stop = 0
        slices = []
        for part in parts:
            start, stop = stop, stop + part.shape[1]
            slices.append(t_bar[:, start:stop])
        for block_grad in pool.map(
            lambda pullback, t_bar_b: pullback(u, t_bar_b), pullbacks, slices
        ):
            grad = grad + block_grad
        return (total, aux), grad

    return value_and_grad
