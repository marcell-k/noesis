"""Render the support-vector-machine equations to PNG files for the Markdown notes."""

from pathlib import Path
from typing import Final

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

DPI: Final = 200
FONT_SIZE: Final = 22
PADDING: Final = 0.2

EQUATIONS: Final[dict[str, str]] = {
    # SVM cost / parameter trade-off
    "eq_c_lambda": r"C \;\sim\; \frac{1}{\lambda}",
    # Gaussian kernel
    "eq_gaussian_kernel": (
        r"K_{\mathrm{gaussian}}\left(x^{(i)}, x^{(j)}\right)"
        r" = \exp\left(-\frac{\left\|x^{(i)} - x^{(j)}\right\|^2}{2\sigma^2}\right)"
    ),
    "eq_gaussian_kernel_sum": (
        r"= \exp\left(-\frac{\sum_{k=1}^{n}"
        r"\left(x_k^{(i)} - x_k^{(j)}\right)^2}{2\sigma^2}\right)"
    ),
    "eq_gamma": r"\gamma = \frac{1}{2\sigma^2}",
    # Cross validation error
    "eq_cv_error": (
        r"\mathrm{CV\ error} = \frac{1}{m_{\mathrm{val}}}"
        r"\sum_{i=1}^{m_{\mathrm{val}}}\mathbf{1}"
        r"\left\{\hat{y}^{(i)} \neq y_{\mathrm{val}}^{(i)}\right\}"
    ),
    # Email features
    "eq_feature_bit": (
        r"x_i = 1 \ \text{if word } i \text{ occurs in the email,}"
        r" \quad x_i = 0 \text{ otherwise}"
    ),
    "eq_feature_vector": (
        r"x = \left[0, \dots, 1, 0, \dots, 1, 0, \dots, 0\right]^T"
        r" \in \mathbb{R}^{n}"
    ),
    "eq_vocab_size": r"n = \left|\mathrm{vocabList}\right| = 1899",
    "eq_word_indices": r"\mathrm{wordIndices} = \left[86, 916, 794, \dots, 531\right]",
}

OUTPUT_DIR: Final = (
    Path(__file__).resolve().parents[3] / "data" / "support_vector_machines" / "images" / "math"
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
    """Render all equations used by the support vector machines notes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in EQUATIONS.items():
        print(render_equation(name, tex))


if __name__ == "__main__":
    main()
