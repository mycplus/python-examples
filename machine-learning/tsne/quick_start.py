"""The snippet from the article: the digits at three perplexities, saved as one picture. Needs matplotlib."""

from __future__ import annotations

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE


def main() -> None:
    X, y = load_digits(return_X_y=True)          # pixels, all on the same 0 to 16 scale

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, perplexity in zip(axes, (5, 30, 100)):
        Z = TSNE(perplexity=perplexity, random_state=0).fit_transform(X)
        ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=6)
        ax.set_title(f"perplexity {perplexity}")
        ax.set_xticks([])
        ax.set_yticks([])                        # the axes have no meaning, so hide them
    fig.savefig("digits-tsne.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
