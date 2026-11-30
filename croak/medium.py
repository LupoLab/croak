r"""The nonlinear medium the signal is generated in, as the forward models see it.

The forward models (:mod:`croak.forward`, :mod:`croak.forward_jax`) integrate the
signal generated at every depth of a medium of thickness :math:`L` and propagate it
to the exit face (:doc:`/explanation/forward_model`). They need four things from the
medium, and ask them through the :class:`Medium` interface rather than by testing its
type:

* :meth:`Medium.propagation`: the fundamental's and the signal's propagation
  constants, the generation prefactor and the path through the medium, as a
  :class:`Propagation`;
* :meth:`Medium.check`: whether the medium can model an interaction at a thickness
  and node count, raising if not;
* :meth:`Medium.depth_points`: the depth nodes the medium itself needs, if any;
* :attr:`Medium.dispersive`: whether it disperses at all.

Two media implement it: :class:`IsotropicSlab`, a named material whose fundamental
and signal share one propagation constant (PG and SD), and
:class:`croak.crystals.CrystalSetup`, a Type I crystal whose second-harmonic signal
has its own (SHG). Public entry points take a :data:`MediumLike` (a medium, a
material name or ``None``) and convert it once with :func:`as_medium`.

The thickness is not part of the medium: it is a fitted quantity (thickness fits,
the thickness bootstrap), so it travels beside the medium as its own argument.

Examples
--------
>>> as_medium("SiO2")
IsotropicSlab(name='SiO2')
>>> as_medium(None).dispersive
False
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import materials
from .interactions import Interaction

__all__ = ["IsotropicSlab", "Medium", "MediumLike", "Propagation", "as_medium"]


@dataclass(frozen=True)
class Propagation:
    """Propagation constants and generation prefactor on a model's grid.

    Every array is in the centred order of the grid the medium was asked on.

    Attributes
    ----------
    beta_in : numpy.ndarray
        Fundamental propagation constant (rad/m).
    beta_sig : numpy.ndarray
        Signal propagation constant (rad/m).
    in_amp : numpy.ndarray
        Real transmission of each fundamental frequency into the medium: ``1``
        where it propagates, ``0`` where the medium absorbs it, so that it generates
        no signal (ones for an isotropic slab).
    sig_amp : numpy.ndarray
        Real generation prefactor of the signal (ones for PG, SD and a
        dispersionless medium).
    path_length : float
        Distance the beams travel through the medium (m); the thickness but for a
        tilted crystal.
    arm_shift : float
        Rate (s/m) at which the arms' delays drift apart with depth
        (:meth:`croak.crystals.CrystalSetup.arm_shift`); ``0`` but for a crystal
        crossed in its principal plane.
    """

    beta_in: NDArray[np.float64]
    beta_sig: NDArray[np.float64]
    in_amp: NDArray[np.float64]
    sig_amp: NDArray[np.float64]
    path_length: float
    arm_shift: float = 0.0

    def arm_props(
        self, omega: ArrayLike, nodes: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        r"""Return the test and gate input propagators, shape ``(N, Q)``.

        Each arm travels to depth ``z_q`` with :attr:`beta_in`, weighted by
        :attr:`in_amp`. With an :attr:`arm_shift` :math:`\kappa`, the test arm also
        carries :math:`e^{i\kappa\Omega(P/2-z_q)}` and the gate its inverse (the
        drift referenced to mid-depth;
        :meth:`croak.crystals.CrystalSetup.arm_shift`).

        Parameters
        ----------
        omega : array_like
            The centred angular-frequency grid (rad/s) the propagation was built
            on.
        nodes : numpy.ndarray
            Depth nodes :math:`z_q` along the path (m).

        Returns
        -------
        tuple of numpy.ndarray
            ``(test, gate)``, rows in DFT-bin order (the forward models' internal
            order); the same array twice without a drift.
        """
        omega_bin = np.fft.ifftshift(np.asarray(omega, dtype=float))
        beta_in = np.fft.ifftshift(self.beta_in)
        in_amp = np.fft.ifftshift(self.in_amp)
        base = np.asarray(
            in_amp[:, None] * np.exp(1j * np.outer(beta_in, nodes)),
            dtype=np.complex128,
        )
        if self.arm_shift == 0.0:
            return base, base
        drift = np.exp(
            1j * self.arm_shift * np.outer(omega_bin, 0.5 * self.path_length - nodes)
        )
        return (
            np.asarray(base * drift, dtype=np.complex128),
            np.asarray(base / drift, dtype=np.complex128),
        )


@runtime_checkable
class Medium(Protocol):
    """What the forward models ask of the medium the signal is generated in.

    Implemented by :class:`IsotropicSlab` and
    :class:`croak.crystals.CrystalSetup`. A new medium implements these four
    members; the forward models then accept it as ``material`` (see
    ``docs/developer_guide/extending.md``).
    """

    @property
    def dispersive(self) -> bool:
        """Whether the medium disperses: ``False`` only for a dispersionless one."""
        ...

    def propagation(
        self, omega: ArrayLike, omega0: float, thickness: float
    ) -> Propagation:
        """Return the propagation constants on the centred grid ``omega``.

        Parameters
        ----------
        omega : array_like
            Centred angular-frequency grid (rad/s).
        omega0 : float
            Pulse carrier (rad/s).
        thickness : float
            Plate thickness (m).

        Returns
        -------
        Propagation
            The two propagation constants, the transmission and prefactor, and the
            path.
        """
        ...

    def check(
        self,
        interaction: Interaction,
        thickness: float,
        npoints: int,
        omega: ArrayLike,
        omega0: float,
        quadrature: str = "gausslegendre",
    ) -> None:
        """Raise unless the medium can model ``interaction`` as configured.

        Parameters
        ----------
        interaction : Interaction
            The nonlinear interaction.
        thickness : float
            Plate thickness (m).
        npoints : int
            Depth quadrature nodes the model will use.
        omega : array_like
            Centred angular-frequency grid (rad/s).
        omega0 : float
            Pulse carrier (rad/s).
        quadrature : str, optional
            The depth quadrature (default ``"gausslegendre"``).

        Raises
        ------
        ValueError
            If the medium cannot model it.
        """
        ...

    def depth_points(
        self, omega: ArrayLike, omega0: float, thickness: float
    ) -> int | None:
        """Return the depth nodes the medium needs, or ``None`` if it sets none.

        Parameters
        ----------
        omega : array_like
            Centred angular-frequency grid (rad/s).
        omega0 : float
            Pulse carrier (rad/s).
        thickness : float
            Plate thickness (m).

        Returns
        -------
        int or None
            The smallest node count that resolves the medium's phase over the
            depth; ``None`` leaves the count to the caller.
        """
        ...


@dataclass(frozen=True)
class IsotropicSlab:
    """An isotropic slab whose fundamental and signal share one propagation constant.

    The medium of PG and SD, whose signal stays at the fundamental's frequencies.
    Its propagation constant is :func:`croak.materials.beta`.

    Parameters
    ----------
    name : str or None, optional
        Material name (:func:`croak.materials.refractive_index`), or ``None``
        (default) for a dispersionless medium.

    Raises
    ------
    TypeError
        If ``name`` is neither a string nor ``None``.

    Examples
    --------
    >>> IsotropicSlab("SiO2").dispersive
    True
    >>> IsotropicSlab().depth_points(np.zeros(4), 1.0, 1e-5) is None
    True
    """

    name: str | None = None

    def __post_init__(self) -> None:
        """Validate the name's type."""
        if self.name is not None and not isinstance(self.name, str):
            raise TypeError(
                f"an isotropic slab's name must be a material name or None, got "
                f"{type(self.name).__name__}"
            )

    @property
    def dispersive(self) -> bool:
        """Whether a material is named (``None`` is dispersionless)."""
        return self.name is not None

    def propagation(
        self, omega: ArrayLike, omega0: float, thickness: float
    ) -> Propagation:
        """Return the slab's propagation constant for both fields.

        Parameters
        ----------
        omega : array_like
            Centred angular-frequency grid (rad/s).
        omega0 : float
            Pulse carrier (rad/s).
        thickness : float
            Slab thickness (m), also the path.

        Returns
        -------
        Propagation
            :func:`croak.materials.beta` as both constants, with unit
            transmission and prefactor.
        """
        omega = np.asarray(omega, dtype=float)
        beta = materials.beta(self.name, omega, omega0)
        ones = np.ones_like(omega)
        return Propagation(beta, beta, ones, ones, float(thickness))

    def check(
        self,
        interaction: Interaction,
        thickness: float,
        npoints: int,
        omega: ArrayLike,
        omega0: float,
        quadrature: str = "gausslegendre",
    ) -> None:
        """Raise if a dispersive slab of non-zero thickness is given for SHG.

        Parameters
        ----------
        interaction : Interaction
            The nonlinear interaction.
        thickness : float
            Slab thickness (m).
        npoints : int
            Depth quadrature nodes (any count serves a slab).
        omega : array_like
            Centred angular-frequency grid (rad/s); unused.
        omega0 : float
            Pulse carrier (rad/s); unused.
        quadrature : str, optional
            The depth quadrature; any serves a slab.

        Raises
        ------
        ValueError
            If the interaction's signal lies away from the carrier (SHG) and the
            slab disperses over a non-zero thickness: the signal would need its
            own propagation constant, which a slab does not have.
        """
        if interaction.omega0_scale != 1.0 and self.dispersive and thickness:
            raise ValueError(
                f"dispersive propagation in an isotropic slab ({self.name!r}) "
                f"cannot model {interaction.name.upper()}: its signal lies near "
                f"{interaction.omega0_scale:g}x the carrier, so it needs its own "
                f"propagation constant; give a croak.crystals.CrystalSetup"
            )

    def depth_points(
        self, omega: ArrayLike, omega0: float, thickness: float
    ) -> int | None:
        """Return ``None``: a slab leaves the node count to the caller.

        Parameters
        ----------
        omega : array_like
            Centred angular-frequency grid (rad/s); unused.
        omega0 : float
            Pulse carrier (rad/s); unused.
        thickness : float
            Slab thickness (m); unused.

        Returns
        -------
        None
            The slab's depth step is the caller's choice.
        """
        return None


#: What the public entry points accept as ``material``: a :class:`Medium`, a
#: material name (an :class:`IsotropicSlab`) or ``None`` (a dispersionless one).
MediumLike = str | Medium | None


def as_medium(material: MediumLike) -> Medium:
    """Convert a ``material`` argument to a :class:`Medium`.

    Parameters
    ----------
    material : str, Medium or None
        A medium, returned unchanged; a material name, giving
        ``IsotropicSlab(material)``; or ``None``, giving the dispersionless
        ``IsotropicSlab(None)``.

    Returns
    -------
    Medium
        The medium.

    Raises
    ------
    TypeError
        If ``material`` is none of these.

    Examples
    --------
    >>> as_medium("BK7")
    IsotropicSlab(name='BK7')
    >>> slab = IsotropicSlab("SiO2")
    >>> as_medium(slab) is slab
    True
    """
    if material is None or isinstance(material, str):
        return IsotropicSlab(material)
    if isinstance(material, Medium):
        return material
    raise TypeError(
        f"material must be a material name, None or a croak.medium.Medium (such as "
        f"a croak.crystals.CrystalSetup), got {type(material).__name__}"
    )
