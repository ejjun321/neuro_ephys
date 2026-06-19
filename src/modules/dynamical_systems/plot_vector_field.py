"""
2D Vector Field Visualization with Matplotlib
==============================================

Plots arrows in 2D space from start points to end points using
matplotlib's quiver, with optional magnitude-based coloring and
a streamlined API matching the 3D companion script.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import plotly.graph_objects as go
from plotly.colors import sample_colorscale


def plot_vector_field_2d(
    starts,
    ends,
    ax=None,
    color="royalblue",
    colormap="viridis",
    colorbar=True,
    scale=None,
    width=0.004,
    headwidth=4,
    headlength=5,
    headaxislength=4.5,
    alpha=1.0,
    title="2D Vector Field",
    xlabel="x",
    ylabel="y",
):
    """
    Plot arrows from starts[i] to ends[i] in 2D space.

    Parameters
    ----------
    starts : array-like, shape (N, 2)
        (x, y) coordinates of each arrow's tail.
    ends : array-like, shape (N, 2)
        (x, y) coordinates of each arrow's tip.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new figure and axes are created if None.
    color : str
        Uniform arrow color used when colormap is None.
    colormap : str or Colormap, optional
        Name of a matplotlib colormap to color arrows by magnitude.
        Set to None to use a single `color` for all arrows.
    colorbar : bool
        Whether to show a colorbar when colormap is not None.
    scale : float, optional
        Quiver scale parameter. Smaller values produce longer arrows.
        Defaults to None (matplotlib auto-scales).
    width : float
        Shaft width as a fraction of the axes width.
    headwidth : float
        Head width as a multiple of shaft width.
    headlength : float
        Head length as a multiple of shaft width.
    headaxislength : float
        Head length at shaft intersection (controls pointed-ness of head).
    alpha : float
        Arrow opacity in [0, 1].
    title : str
        Axes title.
    xlabel, ylabel : str
        Axis labels.

    Returns
    -------
    ax : matplotlib.axes.Axes
    qv : matplotlib.quiver.Quiver
        The underlying Quiver object (useful for further customisation
        or adding a colorbar manually).
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)

    if starts.shape != ends.shape or starts.ndim != 2 or starts.shape[1] != 2:
        raise ValueError("starts and ends must both have shape (N, 2)")

    directions = ends - starts
    x, y = starts[:, 0], starts[:, 1]
    u, v = directions[:, 0], directions[:, 1]
    magnitudes = np.linalg.norm(directions, axis=1)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    # --- Coloring ---
    quiver_kwargs = dict(
        angles="xy",       # arrows reflect actual (x, y) geometry
        scale_units="xy",  # lengths are in data coordinates
        scale=scale if scale is not None else 1.0,
        width=width,
        headwidth=headwidth,
        headlength=headlength,
        headaxislength=headaxislength,
        alpha=alpha,
    )

    if colormap is not None:
        cmap = plt.get_cmap(colormap)
        norm = mcolors.Normalize(vmin=magnitudes.min(), vmax=magnitudes.max())
        qv = ax.quiver(x, y, u, v, magnitudes, cmap=cmap, norm=norm, **quiver_kwargs)
        if colorbar:
            cb = plt.colorbar(qv, ax=ax, pad=0.02)
            cb.set_label("Magnitude")
    else:
        qv = ax.quiver(x, y, u, v, color=color, **quiver_kwargs)

    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return ax, qv

"""
3D Vector Field Visualization with Plotly
==========================================

Plots arrows in 3D space, each starting at a given point and ending at
another point. Arrow shafts are drawn with Scatter3d lines and
arrowheads are drawn with Cone traces (Plotly has no native 3D arrow
primitive, so this is the standard combination).
"""

def plot_vector_field_3d(
    starts,
    ends,
    color="royalblue",
    line_width=4,
    cone_size=0.3,
    colorscale=None,
    title="3D Vector Field",
):
    """
    Plot arrows from `starts[i]` to `ends[i]` in 3D space.

    Parameters
    ----------
    starts : array-like, shape (N, 3)
        Starting (x, y, z) coordinates of each arrow.
    ends : array-like, shape (N, 3)
        Ending (x, y, z) coordinates of each arrow.
    color : str
        Color used for arrows when `colorscale` is None.
    line_width : float
        Width of the arrow shaft lines.
    cone_size : float
        Absolute size of the arrowhead cones. Scale this relative to
        the size of your arrows / domain.
    colorscale : str or list, optional
        If given, arrows are colored by vector magnitude using this
        Plotly colorscale (e.g. "Viridis"), and a color bar is shown.
    title : str
        Plot title.

    Returns
    -------
    fig : plotly.graph_objects.Figure
    """
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)

    if starts.shape != ends.shape or starts.ndim != 2 or starts.shape[1] != 3:
        raise ValueError("starts and ends must both have shape (N, 3)")

    directions = ends - starts
    magnitudes = np.linalg.norm(directions, axis=1)

    traces = []

    if colorscale is not None:
        # Scatter3d can't vary color within/between segments of a single
        # trace in a simple way, so draw one short line trace per arrow,
        # colored according to its magnitude.
        cmin, cmax = magnitudes.min(), magnitudes.max()
        span = cmax - cmin if cmax > cmin else 1.0

        for s, e, m in zip(starts, ends, magnitudes):
            t = (m - cmin) / span
            seg_color = sample_colorscale(colorscale, [t])[0]
            traces.append(
                go.Scatter3d(
                    x=[s[0], e[0]],
                    y=[s[1], e[1]],
                    z=[s[2], e[2]],
                    mode="lines",
                    line=dict(color=seg_color, width=line_width),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
    else:
        # Single trace for all shafts, using None separators so each
        # segment is drawn independently without connecting lines.
        x_lines, y_lines, z_lines = [], [], []
        for s, e in zip(starts, ends):
            x_lines += [s[0], e[0], None]
            y_lines += [s[1], e[1], None]
            z_lines += [s[2], e[2], None]

        traces.append(
            go.Scatter3d(
                x=x_lines,
                y=y_lines,
                z=z_lines,
                mode="lines",
                line=dict(color=color, width=line_width),
                name="Vectors",
                hoverinfo="skip",
            )
        )

    # Arrowheads: one cone per vector, placed at the tip and oriented
    # along the (start -> end) direction.
    cone_kwargs = dict(
        x=ends[:, 0],
        y=ends[:, 1],
        z=ends[:, 2],
        u=directions[:, 0],
        v=directions[:, 1],
        w=directions[:, 2],
        sizemode="absolute",
        sizeref=cone_size,
        anchor="tip",
        name="Arrowheads",
        hovertemplate=(
            "end=(%{x:.2f}, %{y:.2f}, %{z:.2f})"
            "<br>dir=(%{u:.2f}, %{v:.2f}, %{w:.2f})<extra></extra>"
        ),
    )

    if colorscale is not None:
        cone_kwargs["colorscale"] = colorscale
        #cone_kwargs["intensity"] = magnitudes
        cone_kwargs["showscale"] = True
        cone_kwargs["colorbar"] = dict(title="Magnitude")
    else:
        cone_kwargs["colorscale"] = [[0, color], [1, color]]
        cone_kwargs["showscale"] = False

    traces.append(go.Cone(**cone_kwargs))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig

def plot_vector_field_A(A, xpoints=np.linspace(-1, 1, 5), ypoints=np.linspace(-1,1,5), zpoints=np.linspace(-1,1,5)):
    # plot in 2D
    if A.shape[0] == A.shape[1] == 2:
        xs, ys = np.meshgrid(xpoints, ypoints)
        points_t = np.stack([xs.ravel(), ys.ravel()], axis=1)
        points_tp1 = (A@points_t.T).T
        ax, _ = plot_vector_field_2d(starts=points_t, ends=points_tp1)
    # plot in 3D
    elif A.shape[0] == A.shape[1] == 3:
        xs, ys, zs = np.meshgrid(xpoints, ypoints, zpoints)
        points_t = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
        points_tp1 = (A@points_t.T).T
        fig = plot_vector_field_3d(starts=points_t, ends=points_tp1, colorscale='Viridis', cone_size=4)
        fig.show()
    else:
        raise Exception("A must be 2D or 3D to visualize the vector field")


if __name__ == "__main__":
    # ----- 2D Demo 1: rotational field on a uniform grid -----
    grid = np.linspace(-2, 2, 12)
    x, y = np.meshgrid(grid, grid)
    starts = np.column_stack([x.ravel(), y.ravel()])

    u = -starts[:, 1]
    v = starts[:, 0]
    directions = np.column_stack([u, v])

    # Normalise to equal length so the grid looks clean
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms * 0.3

    ends = starts + directions

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Magnitude-coloured
    plot_vector_field_2d(
        starts, ends,
        ax=axes[0],
        colormap="plasma",
        title="Rotational field (magnitude colour)",
    )

    # Single colour
    plot_vector_field_2d(
        starts, ends,
        ax=axes[1],
        colormap=None,
        color="steelblue",
        title="Rotational field (uniform colour)",
    )

    # ----- 2D Demo 2: saddle-point field with non-uniform magnitudes -----
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    starts2 = np.column_stack([x.ravel(), y.ravel()])
    u2 = starts2[:, 0]          # diverges along x
    v2 = -starts2[:, 1]         # converges along y
    directions2 = np.column_stack([u2, v2]) * 0.25
    ends2 = starts2 + directions2

    plot_vector_field_2d(
        starts2, ends2,
        ax=ax2,
        colormap="coolwarm",
        title="Saddle-point field",
    )

    plt.tight_layout()
    plt.savefig("vector_field_2d_demo.png", dpi=150)
    plt.show()
    
    # ----- 3D Demo: a simple rotational (swirl) vector field -----
    grid = np.linspace(-2, 2, 4)
    x, y, z = np.meshgrid(grid, grid, grid)
    starts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

    # u, v rotate around the z-axis, w gives a constant upward drift
    u = -starts[:, 1]
    v = starts[:, 0]
    w = np.full(len(starts), 0.5)

    directions = np.column_stack([u, v, w])
    # Normalize and scale so arrows have a consistent, visible length
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms * 0.6

    ends = starts + directions

    fig = plot_vector_field_3d(
        starts,
        ends,
        colorscale="Viridis",
        cone_size=0.25,
        title="Example 3D Vector Field (rotational flow)",
    )

    fig.write_html("vector_field_demo.html")
    fig.show()

