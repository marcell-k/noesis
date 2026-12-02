"""Generate the figures for the ex4 neural networks learning notes."""

from pathlib import Path
from typing import Final

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.patches import Circle, FancyArrowPatch
lazy from matplotlib.axes import Axes

type Matrix = npt.NDArray[np.float64]

ROOT: Final = Path(__file__).resolve().parents[3]
DATA_DIR: Final = ROOT / "data" / "multi_class_classification"
OUTPUT_DIR: Final = ROOT / "data" / "neural_networks_learning" / "images"

INPUT_X: Final = 1.4
HIDDEN_X: Final = 4.6
OUTPUT_X: Final = 7.8
NODE_Y: Final = [5.0, 4.15, 3.4, 2.4, 1.5]
OUTPUT_Y: Final = [4.4, 3.6, 2.55, 1.5]
NODE_RADIUS: Final = 0.32
INPUT_COLOR: Final = "#1f77b4"
HIDDEN_COLOR: Final = "#e69f00"
OUTPUT_COLOR: Final = "#009e73"
LINE_COLOR: Final = "#9aa0a6"
ERROR_COLOR: Final = "#d62728"


def load_data() -> tuple[Matrix, Matrix, Matrix, Matrix]:
    """Load the digits and the pretrained network weights."""
    data = np.load(DATA_DIR / "digits.npz")
    weights = np.load(DATA_DIR / "nn_weights.npz")
    X = data["X"]
    y = data["y"].flatten()
    theta1 = weights["Theta1"]
    theta2 = weights["Theta2"]
    return X, y, theta1, theta2


def display_data(X: Matrix, path: Path, *, seed: int = 0) -> None:
    """Save a 10 x 10 grid of random 20 x 20 digit images."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(X.shape[0], size=100, replace=False)
    fig, axes = plt.subplots(10, 10, figsize=(7, 7.3))
    for ax, idx in zip(axes.flat, picks, strict=True):
        # MATLAB stores the pixels column by column, hence order="F"
        ax.imshow(X[idx].reshape(20, 20, order="F"), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.02, right=0.98, top=0.94, bottom=0.02)
    fig.suptitle("Random examples from the dataset", fontsize=12)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def display_hidden_units(theta1: Matrix, path: Path) -> None:
    """Save the 25 hidden units as 20 x 20 images of their input weights."""
    units = theta1[:, 1:]  # drop the bias column
    vmin, vmax = float(units.min()), float(units.max())
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    for ax, weights in zip(axes.flat, units, strict=True):
        ax.imshow(weights.reshape(20, 20, order="F"), cmap="gray", vmin=vmin, vmax=vmax)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.02, right=0.98, top=0.92, bottom=0.02)
    fig.suptitle("Visualization of the hidden units", fontsize=12)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def add_node(
    ax: Axes,
    x: float,
    y: float,
    label: str,
    color: str,
) -> None:
    """Draw one network unit with a label."""
    ax.add_patch(Circle((x, y), NODE_RADIUS, facecolor="white", edgecolor=color, lw=2.2))
    ax.text(x, y, label, ha="center", va="center", fontsize=11)


def connect(ax: Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    """Draw one forward connection between two units."""
    ax.plot(
        [x1, x2],
        [y1, y2],
        color=LINE_COLOR,
        lw=0.7,
        alpha=0.75,
        zorder=1,
    )


def draw_layer(
    ax: Axes,
    x: float,
    ys: list[float],
    labels: list[str],
    color: str,
) -> None:
    """Draw one layer of units, using dots instead of a node for an ellipsis."""
    for y, label in zip(ys, labels, strict=True):
        if label == r"$\vdots$":
            ax.text(x, y, label, ha="center", va="center", fontsize=16)
        else:
            add_node(ax, x, y, label, color)


def draw_layers(ax: Axes) -> None:
    """Draw the three layers and all forward connections."""
    draw_layer(
        ax,
        INPUT_X,
        NODE_Y,
        ["+1", "$x_1$", "$x_2$", r"$\vdots$", "$x_{400}$"],
        INPUT_COLOR,
    )
    draw_layer(
        ax,
        HIDDEN_X,
        NODE_Y,
        ["+1", "$a_1$", "$a_2$", r"$\vdots$", "$a_{25}$"],
        HIDDEN_COLOR,
    )
    draw_layer(
        ax,
        OUTPUT_X,
        OUTPUT_Y,
        ["$h_1$", "$h_2$", r"$\vdots$", "$h_{10}$"],
        OUTPUT_COLOR,
    )

    # input -> hidden, skipping the input ellipsis and the hidden bias unit
    for i in [0, 1, 2, 4]:
        for j in [1, 2, 4]:
            connect(ax, INPUT_X, NODE_Y[i], HIDDEN_X, NODE_Y[j])
    # hidden -> output, including the hidden bias unit
    for i in [0, 1, 2, 4]:
        for j in [0, 1, 3]:
            connect(ax, HIDDEN_X, NODE_Y[i], OUTPUT_X, OUTPUT_Y[j])

    ax.text((INPUT_X + HIDDEN_X) / 2, 5.95, r"$\Theta^{(1)}$", ha="center", fontsize=15)
    ax.text((HIDDEN_X + OUTPUT_X) / 2, 5.95, r"$\Theta^{(2)}$", ha="center", fontsize=15)
    ax.text(INPUT_X, 0.55, "Input layer", ha="center", fontsize=10, color="#444444")
    ax.text(HIDDEN_X, 0.55, "Hidden layer", ha="center", fontsize=10, color="#444444")
    ax.text(OUTPUT_X, 0.55, "Output layer", ha="center", fontsize=10, color="#444444")


def make_network_figure(path: Path) -> None:
    """Save the feedforward network diagram."""
    fig, ax = plt.subplots(figsize=(10, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.8, 6.3)
    ax.axis("off")
    draw_layers(ax)

    ax.text(INPUT_X, -0.35, r"$a^{(1)} = x$", ha="center", fontsize=11)
    ax.text(INPUT_X, -0.95, r"(add $a_0^{(1)} = 1$)", ha="center", fontsize=10, color="#555555")
    ax.text(HIDDEN_X, -0.35, r"$z^{(2)} = \Theta^{(1)}a^{(1)}$", ha="center", fontsize=11)
    ax.text(HIDDEN_X, -0.95, r"$a^{(2)} = g(z^{(2)})$", ha="center", fontsize=11)
    ax.text(HIDDEN_X, -1.55, r"(add $a_0^{(2)} = 1$)", ha="center", fontsize=10, color="#555555")
    ax.text(OUTPUT_X, -0.35, r"$z^{(3)} = \Theta^{(2)}a^{(2)}$", ha="center", fontsize=11)
    ax.text(
        OUTPUT_X,
        -0.95,
        r"$a^{(3)} = g(z^{(3)}) = h_\Theta(x)$",
        ha="center",
        fontsize=11,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_backprop_figure(path: Path) -> None:
    """Save the network diagram with the backpropagated error terms."""
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.3, 7.0)
    ax.axis("off")
    draw_layers(ax)

    arrow = FancyArrowPatch(
        (OUTPUT_X - 0.4, 6.35),
        (HIDDEN_X + 0.4, 6.35),
        arrowstyle="-|>",
        mutation_scale=14,
        color=ERROR_COLOR,
        lw=2,
        linestyle="--",
    )
    ax.add_patch(arrow)
    ax.text(
        (HIDDEN_X + OUTPUT_X) / 2,
        6.65,
        r"error terms flow backward",
        ha="center",
        fontsize=10,
        color=ERROR_COLOR,
    )

    ax.text(
        HIDDEN_X,
        -0.35,
        r"$\delta^{(2)} = (\Theta^{(2)})^T\delta^{(3)} \odot g'(z^{(2)})$",
        ha="center",
        fontsize=11,
        color=ERROR_COLOR,
    )
    ax.text(
        HIDDEN_X,
        -0.95,
        r"(remove $\delta_0^{(2)}$)",
        ha="center",
        fontsize=10,
        color=ERROR_COLOR,
    )
    ax.text(
        OUTPUT_X,
        -0.35,
        r"$\delta_k^{(3)} = a_k^{(3)} - y_k$",
        ha="center",
        fontsize=11,
        color=ERROR_COLOR,
    )
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate every figure used by the neural networks learning notes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, _, theta1, _ = load_data()
    display_data(X, OUTPUT_DIR / "ex4_fig_digits.png")
    display_hidden_units(theta1, OUTPUT_DIR / "ex4_fig_hidden_units.png")
    make_network_figure(OUTPUT_DIR / "ex4_fig_network.png")
    make_backprop_figure(OUTPUT_DIR / "ex4_fig_backprop.png")
    print(f"Wrote figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
