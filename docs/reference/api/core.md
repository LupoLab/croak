# Core physics

Grids and transforms, pulse parameterisations, nonlinear interactions, the
forward model, material dispersion and numerical helpers. Begin with
[measurement fundamentals](../../user_guide/fundamentals.md) for units and
conventions, or [modelling the measurement](../../user_guide/models.md) for the
physical assumptions behind these interfaces. The [first retrieval](../../tutorials/01_first_retrieval.md)
shows how the grid, pulse and trace functions fit together.

## Grid and transforms

```{eval-rst}
.. automodule:: croak.grid
   :members:
```

## Pulses

```{eval-rst}
.. automodule:: croak.pulses
   :members:
```

## Interactions

```{eval-rst}
.. automodule:: croak.interactions
   :members:
```

## Forward model

```{eval-rst}
.. automodule:: croak.forward
   :members:
```

## Nonlinear medium

The interface the forward models ask the medium through, the isotropic slab of PG
and SD, and the conversion of a `material` argument. See
[the medium](../../explanation/forward_model.md#the-medium).

```{eval-rst}
.. automodule:: croak.medium
   :members:
```

## Nonlinear crystals

Type I SHG in a uniaxial crystal: the propagation constants of the ordinary
fundamentals and the extraordinary signal, the crystal's angle, and the depth
resolution its phase mismatch needs. {class}`~croak.crystals.CrystalSetup` is a
{class}`~croak.medium.Medium`.

```{eval-rst}
.. automodule:: croak.crystals
   :members:
```

## Two-beam geometry

The crossing beams of a non-collinear SHG FROG, the one source of their angle.

```{eval-rst}
.. automodule:: croak.geometry
   :members:
```

## Geometric smearing

Mask geometry to smearing-kernel statistics for a non-collinear BOXCARS setup;
consumed by the forward model.

```{eval-rst}
.. automodule:: croak.smearing
   :members:
```

## Chromatic focal mixture

An explicit quadrature over the focal plane, with wavelength-dependent amplitude
filters and arrival offsets at each node. It resolves effects approximated by
the reduced Gaussian kernel; matching second moments does not make the models
identical for every field.

```{eval-rst}
.. automodule:: croak.focal
   :members:
```

## Collection aperture

The focal mixture without its full-beam-collection assumption. See
[Modelling the collection aperture](../../howto/collection_aperture.md).

```{eval-rst}
.. automodule:: croak.collection
   :members:

.. autodata:: croak.collection.WEIGHTINGS

.. autodata:: croak.collection.EDGE_SECOND_MOMENT

.. autofunction:: croak.collection.aperture_offset

.. autofunction:: croak.collection.quadrature_hole_diameter
```

## Materials

```{eval-rst}
.. automodule:: croak.materials
   :members:
```

## Gases

```{eval-rst}
.. automodule:: croak.gases
   :members:
```

## Maths utilities

```{eval-rst}
.. automodule:: croak.maths
   :members:
```

## Constants

```{eval-rst}
.. automodule:: croak.constants
   :members:
```
