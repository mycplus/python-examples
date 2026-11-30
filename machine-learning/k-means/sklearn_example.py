"""The same job with scikit-learn: scale, cluster the wine data into three
groups, and assign the held-out wines to the nearest centre."""

from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 178 wines from three cultivars, 13 chemical features: 133 train, 45 test.
# The same split as wine_split() in data.py.
wine = load_wine()
X_train, X_test, _, y_test = train_test_split(
    wine.data, wine.target, test_size=0.25, random_state=42, stratify=wine.target
)

model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0))
model.fit(X_train)
kmeans = model[-1]
print(f"inertia {kmeans.inertia_:.1f} after {kmeans.n_iter_} iterations")
print(f"cluster sizes {sorted(int((kmeans.labels_ == j).sum()) for j in range(3))}")
print(f"held-out ARI {adjusted_rand_score(y_test, model.predict(X_test)):.3f}")
