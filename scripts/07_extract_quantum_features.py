from pathlib import Path

import numpy as np


DATA_PATH = Path(
    "processed/wm811k_3class_16x16.npz"
)

OUTPUT_PATH = Path(
    "processed/quantum_features.npz"
)


def extract_features(image):
    """
    image shape:
    (2,16,16)

    lấy defect channel
    """

    defect = image[1]

    h, w = defect.shape

    regions = [
        defect[:h//2, :w//2],
        defect[:h//2, w//2:],
        defect[h//2:, :w//2],
        defect[h//2:, w//2:],
    ]

    features = []

    for region in regions:
        features.append(
            np.mean(region)
        )

    return np.array(features)


def main():

    data = np.load(DATA_PATH)

    X = data["X"]
    y = data["y"]

    quantum_X = np.array(
        [
            extract_features(img)
            for img in X
        ]
    )

    print(
        "Original:",
        X.shape
    )

    print(
        "Quantum features:",
        quantum_X.shape
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        OUTPUT_PATH,
        X=quantum_X,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
