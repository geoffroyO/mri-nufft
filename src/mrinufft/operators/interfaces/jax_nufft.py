"""JAX NUFFT interface using jax-finufft."""

from __future__ import annotations

from typing import ClassVar
import numpy as np
from numpy.typing import NDArray

from mrinufft._array_compat import JAX_AVAILABLE, get_array_module
from mrinufft._utils import proper_trajectory
from mrinufft.operators.base import FourierOperatorBase

JAX_FINUFFT_AVAILABLE = False
if JAX_AVAILABLE:
    try:
        import jax
        import jax.numpy as jnp
        from jax_finufft import nufft1, nufft2

        JAX_FINUFFT_AVAILABLE = True
    except ImportError:
        pass


DTYPE_R2C = {"float32": "complex64", "float64": "complex128"}


def _get_jax_cpx_dtype(base_cpx_dtype: str) -> str:
    """Get JAX-compatible complex dtype.

    When JAX_ENABLE_X64 is not set, JAX doesn't support 64-bit floats.
    This function returns complex64 in that case to avoid truncation warnings.

    Args:
        base_cpx_dtype: The requested complex dtype (e.g., 'complex128').

    Returns:
        A JAX-compatible complex dtype string.
    """
    if not jax.config.x64_enabled and base_cpx_dtype == "complex128":
        return "complex64"
    return base_cpx_dtype


class MRIJaxFinufft(FourierOperatorBase):
    """MRI Transform Operator using JAX and jax-finufft.

    This operator leverages JAX for efficient computation with:
    - Native autodiff support (no PyTorch wrapper needed)
    - JIT compilation for performance
    - vmap for efficient multi-coil/batch operations

    Parameters
    ----------
    samples : NDArray
        The samples location of shape ``(Nsamples, N_dimensions)``.
        Values should be in the range ``[-pi, pi)``.
    shape : tuple
        Shape of the image space (2D or 3D).
    n_coils : int, default 1
        Number of coils.
    n_batchs : int, default 1
        Number of batches.
    density : bool or NDArray, default False
        Density compensation support.
        - If an array, it will be used for the density.
        - If True, the density compensation will be automatically estimated.
        - If False, density compensation will not be used.
    smaps : NDArray, optional
        Sensitivity maps of shape ``(n_coils, *shape)``.
    eps : float, default 1e-6
        Precision of the NUFFT.
    squeeze_dims : bool, default True
        If True, dimensions of size 1 for coil and batch will be squeezed.

    Notes
    -----
    The JAX backend provides native autodiff support. Unlike other backends,
    you can directly use ``jax.grad`` on functions using this operator:

    >>> nufft = MRIJaxFinufft(samples, shape)
    >>> loss_fn = lambda x: jnp.sum(jnp.abs(nufft.op(x) - kspace_data)**2)
    >>> grad_fn = jax.grad(loss_fn)
    """

    backend: ClassVar[str] = "jax"
    available: ClassVar[bool] = JAX_FINUFFT_AVAILABLE
    autograd_available: ClassVar[bool] = True  # Native JAX autodiff

    def __init__(
        self,
        samples: NDArray,
        shape: tuple[int, ...],
        n_coils: int = 1,
        n_batchs: int = 1,
        density: bool | NDArray = False,
        smaps: NDArray | None = None,
        eps: float = 1e-6,
        squeeze_dims: bool = True,
    ):
        super().__init__()

        self.shape = shape
        self.eps = eps
        self.squeeze_dims = squeeze_dims

        # Normalize and store samples
        samples = proper_trajectory(
            np.ascontiguousarray(samples), normalize="pi"
        )
        self._samples = samples.reshape(-1, len(shape))
        self.dtype = self._samples.dtype

        # Convert samples to JAX arrays (split by dimension for jax-finufft API)
        self._jax_points = tuple(
            jnp.asarray(self._samples[:, i]) for i in range(len(shape))
        )

        # Coil and batch setup
        if n_coils < 1:
            raise ValueError("n_coils should be >= 1")
        self.n_coils = n_coils
        self.n_batchs = n_batchs

        # Density compensation
        self.compute_density(density)

        # Sensitivity maps
        self.compute_smaps(smaps)

    @property
    def norm_factor(self) -> np.floating:
        """Normalization factor of the operator."""
        return np.sqrt(np.prod(self.shape) * (2 ** len(self.shape)))

    @property
    def jax_cpx_dtype(self) -> str:
        """Return JAX-compatible complex dtype.

        When JAX_ENABLE_X64 is not set, returns complex64 instead of complex128
        to avoid truncation warnings.
        """
        return _get_jax_cpx_dtype(str(self.cpx_dtype))

    def _nufft_type2(self, image: jax.Array) -> jax.Array:
        """Type 2 NUFFT: uniform grid to non-uniform points (forward).

        Args:
            image: Complex image of shape ``(*shape,)``.

        Returns:
            K-space data of shape ``(n_samples,)``.
        """
        # jax-finufft nufft2: uniform -> non-uniform
        # iflag=-1 is the default (matches MRI forward convention)
        return nufft2(image, *self._jax_points, eps=self.eps)

    def _nufft_type1(self, kspace: jax.Array) -> jax.Array:
        """Type 1 NUFFT: non-uniform points to uniform grid (adjoint).

        Args:
            kspace: K-space data of shape ``(n_samples,)``.

        Returns:
            Image of shape ``(*shape,)``.
        """
        # jax-finufft nufft1: non-uniform -> uniform
        # iflag=1 is the default (matches MRI adjoint convention)
        return nufft1(self.shape, kspace, *self._jax_points, eps=self.eps)

    def op(self, data: NDArray) -> NDArray:
        """Forward operator: image space to k-space.

        Parameters
        ----------
        data : NDArray
            Input image of shape ``(n_batchs, n_coils, *shape)`` or
            ``(n_batchs, 1, *shape)`` if using SENSE.
            Can be a numpy array or JAX array.

        Returns
        -------
        NDArray
            K-space data of shape ``(n_batchs, n_coils, n_samples)``.
            Returns the same array type as input.
        """
        # Check if input is numpy (for return conversion)
        return_numpy = isinstance(data, np.ndarray)

        self.check_shape(image=data)
        data = jnp.asarray(data, dtype=self.jax_cpx_dtype)

        B, XYZ = self.n_batchs, self.shape
        C, K = self.n_coils, self.n_samples

        if self.uses_sense:
            # SENSE: data is (B, 1, *XYZ), smaps is (C, *XYZ)
            data = data.reshape((B, *XYZ))
            smaps = jnp.asarray(self._smaps, dtype=self.jax_cpx_dtype)

            # Vectorize over coils: multiply by smaps and apply NUFFT
            def forward_coil(smap, img):
                """Forward for single coil: S * F."""
                coil_img = smap * img
                return self._nufft_type2(coil_img)

            # vmap over coils (smaps axis 0), vectorize over batch
            def forward_batch(img):
                return jax.vmap(forward_coil, in_axes=(0, None))(smaps, img)

            ksp = jax.vmap(forward_batch)(data)  # (B, C, K)

        else:
            # Calibrationless: data is (B, C, *XYZ)
            data = data.reshape((B * C, *XYZ))

            # vmap over all coils and batches
            ksp = jax.vmap(self._nufft_type2)(data)  # (B*C, K)
            ksp = ksp.reshape((B, C, K))

        ksp = ksp / self.norm_factor
        ksp = self._safe_squeeze(ksp)

        if return_numpy:
            return np.asarray(ksp)
        return ksp

    def adj_op(self, coeffs: NDArray) -> NDArray:
        """Adjoint operator: k-space to image space.

        Parameters
        ----------
        coeffs : NDArray
            K-space data of shape ``(n_batchs, n_coils, n_samples)``.
            Can be a numpy array or JAX array.

        Returns
        -------
        NDArray
            Image of shape ``(n_batchs, n_coils, *shape)`` or
            ``(n_batchs, 1, *shape)`` if using SENSE.
            Returns the same array type as input.
        """
        # Check if input is numpy (for return conversion)
        return_numpy = isinstance(coeffs, np.ndarray)

        self.check_shape(ksp=coeffs)
        coeffs = jnp.asarray(coeffs, dtype=self.jax_cpx_dtype)

        B, XYZ = self.n_batchs, self.shape
        C, K = self.n_coils, self.n_samples

        # Apply density compensation if available
        if self._density is not None:
            density = jnp.asarray(self._density)
            coeffs = coeffs * density

        coeffs = coeffs.reshape((B, C, K))

        if self.uses_sense:
            # SENSE reconstruction: sum over coils with conjugate smaps
            smaps = jnp.asarray(self._smaps, dtype=self.jax_cpx_dtype)

            def adjoint_coil(smap, ksp_coil):
                """Adjoint for single coil: F^H * S^H."""
                img = self._nufft_type1(ksp_coil)
                return smap.conj() * img

            def adjoint_batch(ksp_batch):
                # vmap over coils and sum
                coil_images = jax.vmap(adjoint_coil)(smaps, ksp_batch)
                return coil_images.sum(axis=0)

            img = jax.vmap(adjoint_batch)(coeffs)  # (B, *XYZ)
            img = img.reshape((B, 1, *XYZ))

        else:
            # Calibrationless
            coeffs_flat = coeffs.reshape((B * C, K))
            img = jax.vmap(self._nufft_type1)(coeffs_flat)  # (B*C, *XYZ)
            img = img.reshape((B, C, *XYZ))

        img = img / self.norm_factor
        img = self._safe_squeeze(img)

        if return_numpy:
            return np.asarray(img)
        return img

    def data_consistency(self, image_data: NDArray, obs_data: NDArray) -> NDArray:
        """Compute the gradient for data consistency: A^H(Ax - y).

        This is more efficient than calling adj_op(op(x) - y) separately
        as it can be JIT-compiled as a single operation.

        Parameters
        ----------
        image_data : NDArray
            Current image estimate.
        obs_data : NDArray
            Observed k-space data.

        Returns
        -------
        NDArray
            Gradient of the data consistency term.
        """
        return self.adj_op(self.op(image_data) - obs_data)

    @FourierOperatorBase.samples.setter
    def samples(self, new_samples: NDArray):
        """Update samples and recompute JAX points."""
        new_samples = proper_trajectory(
            np.ascontiguousarray(new_samples), normalize="pi"
        )
        self._samples = new_samples.reshape(-1, len(self.shape))
        self._jax_points = tuple(
            jnp.asarray(self._samples[:, i]) for i in range(len(self.shape))
        )
        # Recompute density if method was set
        if self._density_method is not None:
            self.compute_density(self._density_method)

    @classmethod
    def pipe(
        cls,
        kspace_loc: NDArray,
        volume_shape: tuple[int, ...],
        max_iter: int = 10,
        normalize: bool = True,
        **kwargs,
    ) -> NDArray:
        """Compute density compensation weights using the pipe method.

        Parameters
        ----------
        kspace_loc : NDArray
            The k-space sample locations.
        volume_shape : tuple
            The volume shape.
        max_iter : int, default 10
            Number of iterations for density estimation.
        normalize : bool, default True
            Whether to normalize the density compensation.

        Returns
        -------
        NDArray
            Density compensation weights.
        """
        if not JAX_FINUFFT_AVAILABLE:
            raise ValueError(
                "jax-finufft is not available, "
                "cannot estimate the density compensation"
            )

        grid_op = cls(samples=kspace_loc, shape=volume_shape, **kwargs)
        density_comp = jnp.ones(kspace_loc.shape[0], dtype=grid_op.jax_cpx_dtype)

        for _ in range(max_iter):
            psf = grid_op.op(grid_op.adj_op(density_comp))
            density_comp = density_comp / jnp.abs(psf).squeeze()

        if normalize:
            test_im = jnp.ones(volume_shape, dtype=grid_op.jax_cpx_dtype)
            test_im_recon = grid_op.adj_op(density_comp * grid_op.op(test_im))
            density_comp = density_comp / jnp.mean(jnp.abs(test_im_recon))

        return np.asarray(density_comp.squeeze())
