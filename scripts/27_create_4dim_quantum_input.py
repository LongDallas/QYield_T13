import numpy as np

from sklearn.decomposition import PCA


INPUT_PATH = (
    "processed/spatial_quantum_features.npz"
)

OUTPUT_PATH = (
    "processed/quantum_input_4d.npz"
)



data=np.load(
    INPUT_PATH
)


X=data["X"]
y=data["y"]


print(
    "Original:",
    X.shape
)


pca=PCA(
    n_components=4,
    random_state=42
)


X4=pca.fit_transform(
    X
)


print(
    "After PCA:",
    X4.shape
)


print(
    "Explained variance:"
)

print(
    pca.explained_variance_ratio_
)


np.savez_compressed(
    OUTPUT_PATH,
    X=X4,
    y=y
)


print(
    "Saved:",
    OUTPUT_PATH
)
