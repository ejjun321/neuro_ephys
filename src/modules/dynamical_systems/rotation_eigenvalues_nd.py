"""
Eigenvalues of an nD Rotation-Scaling Matrix
=============================================

In n dimensions, rotation is defined as a composition of Givens
(plane) rotations.  Each rotation acts in a chosen 2D coordinate
plane (i, j) by angle θ.  Any number of such planes can be composed.
Scaling is a diagonal matrix diag(s₁, …, sₙ).

The full matrix is:

    M = R₁ · R₂ · … · Rₖ · diag(s₁, …, sₙ)

where each Rₖ is a Givens rotation in plane (iₖ, jₖ).
"""

import numpy as np


# ------------------------------------------------------------------ #
#  Matrix builders
# ------------------------------------------------------------------ #

def givens_rotation_matrix(n, i, j, angle_deg):
    """
    n×n Givens rotation matrix in the (i, j) plane by `angle_deg`.

    Parameters
    ----------
    n : int
        Dimension of the space.
    i, j : int
        Indices of the plane of rotation (0-based, i < j).
    angle_deg : float
        Counter-clockwise rotation angle in degrees.

    Returns
    -------
    R : ndarray, shape (n, n)
    """
    if not (0 <= i < j < n):
        raise ValueError(f"Require 0 <= i < j < n, got i={i}, j={j}, n={n}")
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(n)
    R[i, i] =  c
    R[i, j] = -s
    R[j, i] =  s
    R[j, j] =  c
    return R


def rotation_scale_matrix_nd(rotations, scales):
    """
    Build the nD rotation-scaling matrix.

    Parameters
    ----------
    rotations : list of (i, j, angle_deg)
        Each tuple defines a Givens rotation in plane (i, j) by
        `angle_deg` degrees.  Rotations are applied left-to-right
        (i.e. M = R₁ @ R₂ @ … @ Rₖ @ S).
    scales : array-like, shape (n,)
        Per-axis scale factors.  The dimension n is inferred from this.

    Returns
    -------
    M : ndarray, shape (n, n)
    """
    scales = np.asarray(scales, dtype=float)
    n = len(scales)
    M = np.diag(scales)          # start with pure scaling
    for (i, j, angle_deg) in reversed(rotations):   # apply R's left-to-right
        R = givens_rotation_matrix(n, i, j, angle_deg)
        M = R @ M
    return M


# ------------------------------------------------------------------ #
#  Main function
# ------------------------------------------------------------------ #

def rotation_scale_eigenvalues_nd(rotations, scales, verbose=True):
    """
    Eigenvalues and eigenvectors of a general nD rotation-scaling matrix.

    Parameters
    ----------
    rotations : list of (i, j, angle_deg)
        Givens rotations defining the overall rotation.  Each entry is
        a tuple (i, j, angle_deg) where i < j are the plane indices
        (0-based) and angle_deg is the counter-clockwise angle.
        Pass an empty list [] for a pure scaling matrix.
    scales : array-like, shape (n,)
        Per-axis scale factors.  Use a uniform value (e.g. [s]*n) for
        isotropic scaling.

    verbose : bool
        Print a human-readable summary.

    Returns
    -------
    eigenvalues  : ndarray, shape (n,), dtype complex
    eigenvectors : ndarray, shape (n, n), dtype complex
        Columns correspond to eigenvalues.
    M : ndarray, shape (n, n)
        The matrix that was analysed.

    Examples
    --------
    # 2D: 45° rotation, uniform scale 2  (recovers the original script)
    evals, evecs, M = rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 45)],
        scales=[2.0, 2.0],
    )

    # 3D: rotate in XY-plane by 30°, in XZ-plane by 60°; scale (1, 2, 3)
    evals, evecs, M = rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 30), (0, 2, 60)],
        scales=[1.0, 2.0, 3.0],
    )
    """
    scales = np.asarray(scales, dtype=float)
    n = len(scales)

    M = rotation_scale_matrix_nd(rotations, scales)
    eigenvalues, eigenvectors = np.linalg.eig(M)

    # Sort by descending magnitude for consistent output
    order = np.argsort(-np.abs(eigenvalues))
    eigenvalues  = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    if verbose:
        _print_summary_nd(n, rotations, scales, M, eigenvalues, eigenvectors)

    return eigenvalues, eigenvectors, M


# ------------------------------------------------------------------ #
#  Pretty printer
# ------------------------------------------------------------------ #

def _fmt_complex(z, tol=1e-9):
    r = z.real if abs(z.real) > tol else 0.0
    i = z.imag if abs(z.imag) > tol else 0.0
    if i == 0:
        return f"{r:+.6g}"
    sign = "+" if i >= 0 else "-"
    return f"{r:+.6g} {sign} {abs(i):.6g}i"


def _fmt_matrix(M):
    """Return a multi-line string representation of a matrix."""
    n = M.shape[0]
    lines = []
    for row in M:
        entries = "  ".join(f"{v:+.4f}" for v in row)
        lines.append(f"    [ {entries} ]")
    return "\n".join(lines)


def _print_summary_nd(n, rotations, scales, M, eigenvalues, eigenvectors):
    W = 58
    print("=" * W)
    print(f"  {n}D Rotation-Scaling Matrix — Eigenvalue Analysis")
    print("=" * W)
    print(f"  Dimension : {n}")
    print()

    if rotations:
        print("  Rotations (Givens planes):")
        for i, j, a in rotations:
            axis_label = _plane_label(i, j, n)
            print(f"    plane ({i},{j}) {axis_label:10s}  angle = {a}°")
    else:
        print("  Rotations : none (pure scaling)")
    print()

    print(f"  Scale factors : {scales.tolist()}")
    print()

    print("  Matrix M:")
    print(_fmt_matrix(M))
    print()

    print("  Eigenvalues (sorted by |λ| descending):")
    for k, lam in enumerate(eigenvalues):
        mag   = abs(lam)
        angle = np.degrees(np.angle(lam))
        print(f"    λ{k+1:>2} = {_fmt_complex(lam):<28s}  |λ| = {mag:.5g}   ∠λ = {angle:.3f}°")
    print()

    # Character summary
    n_real    = sum(1 for lam in eigenvalues if abs(lam.imag) < 1e-9)
    n_complex = n - n_real
    print("  Spectral character:")
    print(f"    Real eigenvalues    : {n_real}")
    print(f"    Complex eigenvalues : {n_complex}  ({n_complex//2} conjugate pair(s))")

    if n_real == n:
        print("    → Pure scaling/reflection along all axes (no rotation).")
    elif n_complex == n:
        print("    → All eigenvalues complex; no invariant real axis.")
    else:
        print(f"    → {n_real} invariant real axis/axes under the transformation.")

    # Spectral radius and determinant
    spectral_radius = np.max(np.abs(eigenvalues))
    det             = np.linalg.det(M)
    trace           = np.trace(M)
    print()
    print("  Matrix properties:")
    print(f"    Spectral radius ρ(M) = {spectral_radius:.6g}")
    print(f"    Determinant   det(M) = {det.real:.6g}"
          + (f" {det.imag:+.2e}i" if abs(det.imag) > 1e-9 else ""))
    print(f"    Trace          tr(M) = {trace.real:.6g}")
    print(f"    Rank                 = {np.linalg.matrix_rank(M)}")
    print("=" * W)


def _plane_label(i, j, n):
    """Human-readable label for a rotation plane."""
    labels = list("xyzwvuts")          # names for up to 8 axes
    if n <= len(labels):
        return f"({labels[i]}{labels[j]})"
    return ""


# ------------------------------------------------------------------ #
#  Convenience wrappers
# ------------------------------------------------------------------ #

def rotation_scale_eigenvalues_2d(angle_deg, scale_x=1.0, scale_y=None, verbose=True):
    """Thin wrapper matching the original 2D API."""
    sy = scale_x if scale_y is None else scale_y
    return rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, angle_deg)],
        scales=[scale_x, sy],
        verbose=verbose,
    )


def rotation_scale_eigenvalues_3d(
    angle_xy=0.0, angle_xz=0.0, angle_yz=0.0,
    scale_x=1.0, scale_y=1.0, scale_z=1.0,
    verbose=True,
):
    """
    Convenience wrapper for 3D with named rotation planes.
    Applies XY → XZ → YZ rotations in that order.
    """
    rotations = []
    if angle_xy: rotations.append((0, 1, angle_xy))
    if angle_xz: rotations.append((0, 2, angle_xz))
    if angle_yz: rotations.append((1, 2, angle_yz))
    return rotation_scale_eigenvalues_nd(
        rotations=rotations,
        scales=[scale_x, scale_y, scale_z],
        verbose=verbose,
    )


# ------------------------------------------------------------------ #
#  Demo
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    SEP = "\n" + "─" * 58

    # ── 2D (recovers original behaviour) ──────────────────────────
    print(SEP)
    print("  2D: 45° rotation, uniform scale 2")
    rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 45)],
        scales=[2.0, 2.0],
    )

    # ── 3D: single plane rotation ──────────────────────────────────
    print(SEP)
    print("  3D: 90° XY-rotation, non-uniform scale (1, 2, 3)")
    rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 90)],
        scales=[1.0, 2.0, 3.0],
    )

    # ── 3D: two rotation planes ────────────────────────────────────
    print(SEP)
    print("  3D: 30° XY + 60° XZ rotation, uniform scale 2")
    rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 30), (0, 2, 60)],
        scales=[2.0, 2.0, 2.0],
    )

    # ── 4D: three rotation planes ──────────────────────────────────
    print(SEP)
    print("  4D: 45° in (0,1), 30° in (2,3), scale (1,1,2,2)")
    rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 45), (2, 3, 30)],
        scales=[1.0, 1.0, 2.0, 2.0],
    )

    # ── 5D: pure scaling (no rotation) ────────────────────────────
    print(SEP)
    print("  5D: pure scaling (no rotation)")
    rotation_scale_eigenvalues_nd(
        rotations=[],
        scales=[1.0, 2.0, 3.0, 4.0, 5.0],
    )

    # ── 6D: many rotations ─────────────────────────────────────────
    print(SEP)
    print("  6D: rotations in (0,1), (2,3), (4,5), uniform scale 3")
    rotation_scale_eigenvalues_nd(
        rotations=[(0, 1, 60), (2, 3, 120), (4, 5, 45)],
        scales=[3.0] * 6,
    )
