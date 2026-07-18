from pathlib import Path

import numpy as np

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


INPUT_PATH = Path(
    "processed/spatial_quantum_features.npz"
)

OUTPUT_PATH = Path(
    "processed/quantum_input_features.npz"
)


def main():

    data = np.load(INPUT_PATH)

    X = data["X"]
    y = data["y"]


    print("Original shape:")
    print(X.shape)


    # LDA projection
    lda = LinearDiscriminantAnalysis(
        n_components=2
    )


    X_reduced = lda.fit_transform(
        X,
        y
    )


    print("\nAfter LDA:")
    print(X_reduced.shape)


    print("\nExplained information:")
    print(
        lda.explained_variance_ratio_
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    np.savez_compressed(
        OUTPUT_PATH,
        X=X_reduced,
        y=y
    )


    print(
        "\nSaved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
