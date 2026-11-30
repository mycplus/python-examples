"""The same job with scikit-learn: scale, cluster the wine data into three
groups, and assign the held-out wines to the nearest centre."""

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import wine_split

X_train, X_test, _, y_test = wine_split()[:4]

model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=0))
model.fit(X_train)
kmeans = model[-1]
print(f"inertia {kmeans.inertia_:.1f} after {kmeans.n_iter_} iterations")
print(f"cluster sizes {sorted(int((kmeans.labels_ == j).sum()) for j in range(3))}")
print(f"held-out ARI {adjusted_rand_score(y_test, model.predict(X_test)):.3f}")
