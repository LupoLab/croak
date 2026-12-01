# Extending interactions, media and solvers

An extension must specify both the physical model it implements and the
interfaces through which it is used. Start with the existing implementation
closest to the intended behaviour, and state unsupported combinations explicitly.

## Interactions

Define the signal, carrier relation and derivative convention together. Test the
local derivative with complex perturbations before checking a full trace. The
[interaction physics](../explanation/interactions.md) page gives the implemented
kernels.

### Define a local kernel

A new geometry is a small subclass:

```python
import numpy as np
from croak.interactions import Interaction

class THG(Interaction):           # third-harmonic generation, s = E^2 G
    name = "thg"
    omega0_scale = 3.0            # signal near 3*omega0

    def signal(self, test, gate):
        return test**2 * gate

    def signal_adjoint(self, test, gate, s_bar):
        test_bar = 2.0 * np.conj(test) * np.conj(gate) * s_bar
        gate_bar = np.conj(test**2) * s_bar
        return test_bar, gate_bar
```

This defines a thin-medium local kernel and its analytic derivative. Register an
instance in {data}`~croak.interactions.INTERACTIONS`, or pass an instance to a
NumPy interface that accepts it. Registration alone does **not** add a new JAX
kernel: the JAX forward implementation dispatches supported names explicitly.
Implement and test that path before advertising support in AD solvers. Automatic
differentiation can differentiate a JAX kernel once it is expressed there; it
cannot infer the implementation from an arbitrary NumPy subclass.

[Geometric smearing](../explanation/forward_model.md#geometric-smearing) is
modelled for three interactions only. PG and SD write their signal as a product
of *three* separately shifted replicas
({meth}`~croak.interactions.Interaction.smeared_shifts` and
{meth}`~croak.interactions.Interaction.smeared_signal`), because the factors that
coincide in the 1-D model acquire different arrival times across the focal spot.
SHG has two beams, so its smearing is a pure delay blur with no shape parameter
({func}`~croak.smearing.shg_two_beam_kernel`). Both forward models refuse a kernel
for any other interaction, a new one included, with a `ValueError` from
{func}`~croak.smearing.check_kernel`. Supporting smearing for a new interaction
means deriving its form for the beam geometry, implementing it in both forward
models (the JAX one dispatches by name), adding the name to `check_kernel`, and
testing it against an independent average over the focus.


## Media

The forward models take the nonlinear medium as `material` and ask it, through
the {class}`croak.medium.Medium` interface, for everything they need (see
[the medium](../explanation/forward_model.md#the-medium)). A new medium is a class
with four members; it does not subclass anything, because `Medium` is a
`typing.Protocol` checked at run time by {func}`~croak.medium.as_medium`:

```python
from dataclasses import dataclass

import numpy as np
from croak.medium import Propagation


@dataclass(frozen=True)                # a medium is a fixed description
class Lossless:
    """A dispersionless medium that refuses SHG at any thickness."""

    @property
    def dispersive(self) -> bool:
        return False

    def propagation(self, omega, omega0, thickness):
        omega = np.asarray(omega, dtype=float)
        zeros, ones = np.zeros_like(omega), np.ones_like(omega)
        # beta_in, beta_sig, in_amp, sig_amp, path_length (arm_shift defaults to 0)
        return Propagation(zeros, zeros, ones, ones, float(thickness))

    def check(self, interaction, thickness, npoints, omega, omega0,
              quadrature="gausslegendre"):
        if interaction.name == "shg" and thickness:
            raise ValueError("Lossless has no propagation constant at 2*omega0")

    def depth_points(self, omega, omega0, thickness):
        return None                    # the caller's npoints
```

What each member must honour:

- {meth}`~croak.medium.Medium.propagation` returns arrays on the centred grid it is
  given. `beta_in` and `beta_sig` keep their carrier wavevectors in one common frame
  (see the crystal's derivation in
  [the forward model](../explanation/forward_model.md#shg-in-a-type-i-crystal)),
  `in_amp` is zero at fundamentals the medium absorbs and `sig_amp` at signal
  frequencies it does not generate, and `path_length` is the depth the quadrature
  runs over. Every entry must be finite: zero what the model cannot describe.
- {meth}`~croak.medium.Medium.check` raises a `ValueError` for any interaction,
  thickness, node count or quadrature the medium cannot model. It is the only
  guard: the forward models call it before `propagation`.
- {meth}`~croak.medium.Medium.depth_points` returns the node count the medium's
  phase needs, or `None` when the caller's count is fine; `check` should refuse
  fewer.
- {attr}`~croak.medium.Medium.dispersive` is `False` only when the medium does not
  disperse at all; the generation envelope and the thickness fit refuse it.

The thickness is not a field of the medium: it is fitted, so it travels beside it.
The paths built on one shared propagation constant (the thickness fit, the focal
mixture, `depth_transverse`) accept an {class}`~croak.medium.IsotropicSlab` only and
refuse any other medium. Test a new medium against an independent reference (an
analytic depth integral or an exact pair sum, as `tests/test_forward_crystal.py`
does for the crystal), and check the hand adjoint with finite differences.

## Solvers

The retrieval wrapper selects a solver through
{data}`croak.retrieve.ALGORITHMS`. See the
[retrieval API](../reference/api/retrieval.md) for the base interface, result
object, and progress reporting. An added solver must expose its supported
parameters consistently and identify which forward-model and regularisation
options it accepts.

Check derivatives and numerical behaviour using the approach in
[numerical validation](validation.md). Document scientific behaviour in the
[user guide](../user_guide/retrieval.md) as well as the API.
