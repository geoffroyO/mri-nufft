"""Test JAX native autodifferentiation for the JAX backend.

This module tests the JAX backend's native autodiff capabilities:
- jax.grad w.r.t. image data
- jax.grad w.r.t. trajectory (k-space locations)
- jax.jit compilation
- jax.vmap compatibility
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pytest_cases import parametrize_with_cases, parametrize, fixture
from case_trajectories import CasesTrajectories

from helpers import assert_almost_allclose

JAX_AVAILABLE = True
try:
    import jax
    import jax.numpy as jnp
    from mrinufft.operators.interfaces.jax_nufft import MRIJaxFinufft, JAX_FINUFFT_AVAILABLE
except ImportError:
    JAX_AVAILABLE = False
    JAX_FINUFFT_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not (JAX_AVAILABLE and JAX_FINUFFT_AVAILABLE),
    reason="JAX or jax-finufft not available",
)


# ========================
# Fixtures
# ========================


@fixture(scope="module")
@parametrize(
    "n_coils, sense",
    [
        (1, False),
        (4, False),
        (4, True),
    ],
)
@parametrize_with_cases(
    "kspace_loc, shape",
    cases=[
        CasesTrajectories.case_grid2D,
        CasesTrajectories.case_nyquist_radial2D,
    ],
)
def jax_operator(
    request,
    kspace_loc: np.ndarray,
    shape: tuple[int, ...],
    n_coils: int,
    sense: bool,
):
    """Create JAX NUFFT operator for autodiff testing."""
    if sense:
        smaps = 1j * np.random.rand(n_coils, *shape)
        smaps += np.random.rand(n_coils, *shape)
        smaps = smaps.astype(np.complex64)
        smaps /= np.linalg.norm(smaps, axis=0)
    else:
        smaps = None

    kspace_loc = kspace_loc.astype(np.float32)
    return MRIJaxFinufft(
        samples=kspace_loc,
        shape=shape,
        n_coils=n_coils,
        smaps=smaps,
        squeeze_dims=False,
    )


@fixture(scope="module")
def image_data(jax_operator):
    """Generate random image data as JAX array."""
    rng = np.random.default_rng(42)
    if jax_operator.uses_sense:
        img_shape = (jax_operator.n_batchs, 1, *jax_operator.shape)
    else:
        img_shape = (jax_operator.n_batchs, jax_operator.n_coils, *jax_operator.shape)
    data = rng.standard_normal(img_shape) + 1j * rng.standard_normal(img_shape)
    return jnp.asarray(data.astype(np.complex64))


@fixture(scope="module")
def kspace_data(jax_operator):
    """Generate random k-space data as JAX array."""
    rng = np.random.default_rng(42)
    ksp_shape = (jax_operator.n_batchs, jax_operator.n_coils, jax_operator.n_samples)
    data = rng.standard_normal(ksp_shape) + 1j * rng.standard_normal(ksp_shape)
    return jnp.asarray(data.astype(np.complex64))


# ========================
# Test: jax.grad w.r.t. image
# ========================


def test_grad_wrt_image_forward(jax_operator, image_data, kspace_data):
    """Test gradient of forward operator w.r.t. image data."""

    def loss_fn(img):
        ksp = jax_operator.op(img)
        return jnp.sum(jnp.abs(ksp - kspace_data) ** 2).real

    # Compute gradient
    grad_fn = jax.grad(loss_fn)
    grad = grad_fn(image_data)

    # Verify gradient shape matches image shape
    assert grad.shape == image_data.shape, (
        f"Gradient shape {grad.shape} != image shape {image_data.shape}"
    )

    # Verify gradient is finite
    assert jnp.all(jnp.isfinite(grad)), "Gradient contains NaN or Inf"

    # Verify gradient is non-zero (sanity check)
    assert jnp.abs(grad).max() > 0, "Gradient is all zeros"


def test_grad_wrt_kspace_adjoint(jax_operator, image_data, kspace_data):
    """Test gradient of adjoint operator w.r.t. k-space data."""

    def loss_fn(ksp):
        img = jax_operator.adj_op(ksp)
        return jnp.sum(jnp.abs(img - image_data) ** 2).real

    # Compute gradient
    grad_fn = jax.grad(loss_fn)
    grad = grad_fn(kspace_data)

    # Verify gradient shape matches k-space shape
    assert grad.shape == kspace_data.shape, (
        f"Gradient shape {grad.shape} != kspace shape {kspace_data.shape}"
    )

    # Verify gradient is finite
    assert jnp.all(jnp.isfinite(grad)), "Gradient contains NaN or Inf"

    # Verify gradient is non-zero
    assert jnp.abs(grad).max() > 0, "Gradient is all zeros"


def test_grad_data_consistency(jax_operator, image_data, kspace_data):
    """Test gradient of data consistency term A^H(Ax - y).

    Note: JAX uses Wirtinger derivatives for complex functions.
    For f(z) = |Az - y|^2, the gradient ∂f/∂z* = A^H(Az - y).
    JAX's grad returns the conjugate of this, so we compare with conj(A^H(Az-y)).
    """

    def loss_fn(img):
        # Standard data consistency: ||Ax - y||^2
        residual = jax_operator.op(img) - kspace_data
        return jnp.sum(jnp.abs(residual) ** 2).real

    # Compute gradient using jax.grad
    grad_auto = jax.grad(loss_fn)(image_data)

    # Compute gradient analytically: 2 * conj(A^H(Ax - y))
    # JAX returns conjugate of Wirtinger derivative for real-valued loss
    residual = jax_operator.op(image_data) - kspace_data
    grad_analytic = 2 * jnp.conj(jax_operator.adj_op(residual))

    # They should match
    assert_almost_allclose(
        np.asarray(grad_auto),
        np.asarray(grad_analytic),
        atol=1e-4,
        rtol=1e-4,
        mismatch=5,
    )


# ========================
# Test: jax.grad w.r.t. trajectory
# ========================


def test_grad_wrt_trajectory_forward(jax_operator):
    """Test gradient of forward operator w.r.t. trajectory.

    This test uses a simple single-image case to verify trajectory gradients
    work correctly with jax-finufft.
    """
    from jax_finufft import nufft2

    # Create simple test image matching operator dtype
    rng = np.random.default_rng(42)
    img = rng.standard_normal(jax_operator.shape) + 1j * rng.standard_normal(jax_operator.shape)
    img = jnp.asarray(img.astype(np.complex64))

    # Get trajectory points from operator (ensure float32)
    points = tuple(p.astype(jnp.float32) for p in jax_operator._jax_points)

    def loss_fn(pts):
        """Loss as function of trajectory points."""
        ksp = nufft2(img, *pts, eps=jax_operator.eps)
        return jnp.sum(jnp.abs(ksp) ** 2).real

    # Compute gradient w.r.t. each trajectory dimension
    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(points)

    # Verify we get gradients for each dimension
    assert len(grads) == len(jax_operator.shape), (
        f"Expected {len(jax_operator.shape)} gradient arrays, got {len(grads)}"
    )

    # Verify shapes and finiteness
    for i, g in enumerate(grads):
        assert g.shape == (jax_operator.n_samples,), (
            f"Gradient {i} shape {g.shape} != ({jax_operator.n_samples},)"
        )
        assert jnp.all(jnp.isfinite(g)), f"Gradient {i} contains NaN or Inf"


def test_grad_wrt_trajectory_adjoint(jax_operator):
    """Test gradient of adjoint operator w.r.t. trajectory.

    This test uses a simple single-kspace case to verify trajectory gradients
    work correctly with jax-finufft.
    """
    from jax_finufft import nufft1

    # Create simple test kspace matching operator dtype
    rng = np.random.default_rng(42)
    ksp = rng.standard_normal(jax_operator.n_samples) + 1j * rng.standard_normal(jax_operator.n_samples)
    ksp = jnp.asarray(ksp.astype(np.complex64))

    # Get trajectory points (ensure float32)
    points = tuple(p.astype(jnp.float32) for p in jax_operator._jax_points)

    def loss_fn(pts):
        """Loss as function of trajectory points."""
        img = nufft1(jax_operator.shape, ksp, *pts, eps=jax_operator.eps)
        return jnp.sum(jnp.abs(img) ** 2).real

    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(points)

    assert len(grads) == len(jax_operator.shape)
    for i, g in enumerate(grads):
        assert g.shape == (jax_operator.n_samples,)
        assert jnp.all(jnp.isfinite(g))


# ========================
# Test: jax.jit compilation
# ========================


def test_jit_forward(jax_operator, image_data):
    """Test that forward operator works under jax.jit."""

    @jax.jit
    def forward_jit(img):
        return jax_operator.op(img)

    # First call (compilation)
    ksp1 = forward_jit(image_data)

    # Second call (cached)
    ksp2 = forward_jit(image_data)

    # Results should be identical
    assert_allclose(np.asarray(ksp1), np.asarray(ksp2), rtol=1e-6)

    # Compare with non-JIT version
    ksp_ref = jax_operator.op(image_data)
    assert_allclose(np.asarray(ksp1), np.asarray(ksp_ref), rtol=1e-4)


def test_jit_adjoint(jax_operator, kspace_data):
    """Test that adjoint operator works under jax.jit."""

    @jax.jit
    def adjoint_jit(ksp):
        return jax_operator.adj_op(ksp)

    img1 = adjoint_jit(kspace_data)
    img2 = adjoint_jit(kspace_data)

    assert_allclose(np.asarray(img1), np.asarray(img2), rtol=1e-6)

    img_ref = jax_operator.adj_op(kspace_data)
    assert_allclose(np.asarray(img1), np.asarray(img_ref), rtol=1e-5)


def test_jit_grad(jax_operator, image_data, kspace_data):
    """Test that gradient computation works under jax.jit."""

    def loss_fn(img):
        return jnp.sum(jnp.abs(jax_operator.op(img) - kspace_data) ** 2).real

    grad_fn = jax.jit(jax.grad(loss_fn))

    grad1 = grad_fn(image_data)
    grad2 = grad_fn(image_data)

    assert_allclose(np.asarray(grad1), np.asarray(grad2), rtol=1e-6)


# ========================
# Test: jax.vmap compatibility
# ========================


def test_vmap_over_batch(jax_operator):
    """Test that operator works with jax.vmap over an extra batch dimension."""
    rng = np.random.default_rng(123)

    # Create a batch of images (extra dimension)
    batch_size = 3
    if jax_operator.uses_sense:
        single_shape = (jax_operator.n_batchs, 1, *jax_operator.shape)
    else:
        single_shape = (jax_operator.n_batchs, jax_operator.n_coils, *jax_operator.shape)

    batch_images = rng.standard_normal((batch_size, *single_shape))
    batch_images = batch_images + 1j * rng.standard_normal((batch_size, *single_shape))
    batch_images = jnp.asarray(batch_images.astype(np.complex64))

    # Use vmap to process batch
    batched_op = jax.vmap(jax_operator.op)
    batch_kspace = batched_op(batch_images)

    # Verify output shape
    expected_ksp_shape = (
        batch_size,
        jax_operator.n_batchs,
        jax_operator.n_coils,
        jax_operator.n_samples,
    )
    assert batch_kspace.shape == expected_ksp_shape, (
        f"Expected {expected_ksp_shape}, got {batch_kspace.shape}"
    )

    # Verify each element matches individual computation
    for i in range(batch_size):
        single_result = jax_operator.op(batch_images[i])
        assert_allclose(
            np.asarray(batch_kspace[i]),
            np.asarray(single_result),
            rtol=1e-5,
        )


def test_vmap_grad(jax_operator, kspace_data):
    """Test that vmap works with gradient computation."""
    rng = np.random.default_rng(456)

    batch_size = 2
    if jax_operator.uses_sense:
        single_shape = (jax_operator.n_batchs, 1, *jax_operator.shape)
    else:
        single_shape = (jax_operator.n_batchs, jax_operator.n_coils, *jax_operator.shape)

    batch_images = rng.standard_normal((batch_size, *single_shape))
    batch_images = batch_images + 1j * rng.standard_normal((batch_size, *single_shape))
    batch_images = jnp.asarray(batch_images.astype(np.complex64))

    def loss_fn(img):
        return jnp.sum(jnp.abs(jax_operator.op(img) - kspace_data) ** 2).real

    # vmap over gradient function
    batched_grad = jax.vmap(jax.grad(loss_fn))
    batch_grads = batched_grad(batch_images)

    # Verify shape
    assert batch_grads.shape == batch_images.shape

    # Verify each gradient matches individual computation
    single_grad_fn = jax.grad(loss_fn)
    for i in range(batch_size):
        single_grad = single_grad_fn(batch_images[i])
        assert_allclose(
            np.asarray(batch_grads[i]),
            np.asarray(single_grad),
            rtol=1e-5,
        )


# ========================
# Test: value_and_grad
# ========================


def test_value_and_grad(jax_operator, image_data, kspace_data):
    """Test jax.value_and_grad for efficient loss + gradient computation."""

    def loss_fn(img):
        residual = jax_operator.op(img) - kspace_data
        return jnp.sum(jnp.abs(residual) ** 2).real

    # Compute loss and gradient together
    loss, grad = jax.value_and_grad(loss_fn)(image_data)

    # Verify loss is scalar and finite
    assert loss.shape == (), f"Loss should be scalar, got shape {loss.shape}"
    assert jnp.isfinite(loss), "Loss is NaN or Inf"

    # Verify gradient
    assert grad.shape == image_data.shape
    assert jnp.all(jnp.isfinite(grad))

    # Verify loss matches direct computation
    loss_direct = loss_fn(image_data)
    assert_allclose(float(loss), float(loss_direct), rtol=1e-6)


# ========================
# Test: Second-order derivatives (Hessian-vector product)
# ========================


def test_hvp(jax_operator, image_data, kspace_data):
    """Test Hessian-vector product computation."""

    def loss_fn(img):
        residual = jax_operator.op(img) - kspace_data
        return jnp.sum(jnp.abs(residual) ** 2).real

    # Random vector for HVP
    rng = np.random.default_rng(789)
    v = rng.standard_normal(image_data.shape) + 1j * rng.standard_normal(image_data.shape)
    v = jnp.asarray(v.astype(np.complex64))

    # Compute HVP using forward-over-reverse
    def hvp(f, x, v):
        return jax.jvp(jax.grad(f), (x,), (v,))[1]

    hv = hvp(loss_fn, image_data, v)

    # Verify shape and finiteness
    assert hv.shape == image_data.shape
    assert jnp.all(jnp.isfinite(hv)), "HVP contains NaN or Inf"
