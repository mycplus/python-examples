"""The snippet from the article: a tree of 178 wines, a picture of it and a cut into three groups. Needs matplotlib."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler


def main() -> None:
    wine = load_wine()
    X = StandardScaler().fit_transform(wine.data)

    tree = linkage(X, method="ward")
    print("last five merges:", tree[-5:, 2].round(1))

    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(tree, truncate_mode="lastp", p=20, ax=ax)      # show only the last 20 groups
    ax.set_ylabel("height of the merge")
    fig.savefig("wine-tree.png", dpi=150, bbox_inches="tight")

    groups = fcluster(tree, t=3, criterion="maxclust")        # ask for three groups
    for g in np.unique(groups):
        print("group", g, "varieties", np.bincount(wine.target[groups == g], minlength=3))


if __name__ == "__main__":
    main()
