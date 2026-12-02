"""Render the linear regression equations to PNG files for the Markdown notes."""

from pathlib import Path
from typing import Final

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

DPI: Final = 200
FONT_SIZE: Final = 22
PADDING: Final = 0.2

EQUATIONS: Final[dict[str, str]] = {
    "eq_hypothesis_1var": r"h_\theta(x) = \theta^T x = \theta_0 + \theta_1 x_1",
    "eq_cost": (
        r"J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}\left(h_\theta(x^{(i)}) - y^{(i)}\right)^2"
        r" = \frac{1}{2m}(X\theta - \vec{y})^T(X\theta - \vec{y})"
    ),
    "eq_gradient_descent": (
        r"\theta_j \colon\!\!= \theta_j - \alpha\,\frac{1}{m}\sum_{i=1}^{m}"
        r"\left(h_\theta(x^{(i)}) - y^{(i)}\right)x_j^{(i)}"
    ),
    "eq_gradient_descent_vec": (
        r"\theta \colon\!\!= \theta - \frac{\alpha}{m}X^T(X\theta - \vec{y})"
    ),
    "eq_hypothesis_multi": (r"h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_n x_n"),
    "eq_feature_normalization": r"x_j \colon\!\!= \frac{x_j - \mu_j}{\sigma_j}",
    "eq_normal_equation": r"\theta = (X^T X)^{-1} X^T \vec{y}",
}

OUTPUT_DIR: Final = (
    Path(__file__).resolve().parents[2] / "data" / "linear_regression" / "images" / "math"
)


def render_equation(name: str, tex: str) -> Path:
    """Render one LaTeX equation to a white-background PNG."""
    path = OUTPUT_DIR / f"{name}.png"
    figure = Figure(figsize=(0.01, 0.01))
    FigureCanvasAgg(figure)
    figure.patch.set_facecolor("white")
    figure.text(
        0,
        0,
        f"${tex}$",
        fontsize=FONT_SIZE,
        color="black",
        ha="left",
        va="bottom",
    )
    figure.savefig(
        path,
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=PADDING,
    )
    return path


def main() -> None:
    """Render all equations used by the linear regression notes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in EQUATIONS.items():
        print(render_equation(name, tex))


if __name__ == "__main__":
    main()
