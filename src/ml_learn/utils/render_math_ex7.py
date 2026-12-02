"""Render the K-means and PCA equations to PNG files for the Markdown notes."""

from pathlib import Path
from typing import Final

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

DPI: Final = 200
FONT_SIZE: Final = 22
PADDING: Final = 0.2

EQUATIONS: Final[dict[str, str]] = {
    # K-means
    "eq_closest_centroid": (
        r"c^{(i)} := \underset{j}{\operatorname{argmin}}"
        r"\left\|x^{(i)} - \mu_j\right\|^2"
    ),
    "eq_centroid_mean": (
        r"\mu_k := \frac{1}{\left|C_k\right|}\sum_{i \in C_k} x^{(i)}"
    ),
    "eq_distortion": (
        r"J\left(c^{(1)}, \dots, c^{(m)}, \mu_1, \dots, \mu_K\right)"
        r" = \frac{1}{m}\sum_{i=1}^{m}\left\|x^{(i)} - \mu_{c^{(i)}}\right\|^2"
    ),
    # Image compression
    "eq_bits_original": r"128 \times 128 \times 24 = 393{,}216\ \text{bits}",
    "eq_bits_compressed": (
        r"16 \times 24 + 128 \times 128 \times 4 = 65{,}920\ \text{bits}"
    ),
    "eq_compression_factor": r"\frac{393{,}216}{65{,}920} \approx 6",
    # PCA
    "eq_covariance": r"\Sigma = \frac{1}{m}X^T X",
    "eq_svd": r"\left[U, S, V\right] = \operatorname{svd}\left(\Sigma\right)",
    "eq_projection": (
        r"z^{(i)} = U_{\mathrm{reduce}}^T x^{(i)}, \qquad"
        r" U_{\mathrm{reduce}} = U\left(:, 1{:}K\right)"
    ),
    "eq_recovery": (
        r"x_{\mathrm{approx}}^{(i)} = U_{\mathrm{reduce}}\, z^{(i)}"
    ),
    "eq_face_dimensions": (
        r"x^{(i)} \in \mathbb{R}^{1024} \;\longrightarrow\;"
        r" z^{(i)} \in \mathbb{R}^{100}"
    ),
    "eq_variance_kept": (
        r"\text{variance kept} = \frac{\sum_{i=1}^{K} S_{ii}}"
        r"{\sum_{i=1}^{n} S_{ii}}"
    ),
}

OUTPUT_DIR: Final = (
    Path(__file__).resolve().parents[3] / "data" / "kmeans_clustering_pca" / "images" / "math"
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
    """Render all equations used by the K-means and PCA notes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in EQUATIONS.items():
        print(render_equation(name, tex))


if __name__ == "__main__":
    main()
