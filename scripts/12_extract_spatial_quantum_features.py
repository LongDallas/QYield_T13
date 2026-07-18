from pathlib import Path

import numpy as np


INPUT_PATH = Path(
    "processed/wm811k_3class_16x16.npz"
)

OUTPUT_PATH = Path(
    "processed/spatial_quantum_features.npz"
)


def extract_spatial_features(image):
    """
    Input:
        image: (2,16,16)

    Output:
        16 spatial features
    """

    defect_map = image[1]

    features = []

    patch_size = 4

    for row in range(0,16,patch_size):

        for col in range(0,16,patch_size):

            patch = defect_map[
                row:row+patch_size,
                col:col+patch_size
            ]

            density = np.mean(patch)

            features.append(
                density
            )

    return np.array(features)



def main():

    data = np.load(INPUT_PATH)

    X = data["X"]
    y = data["y"]


    spatial_X = np.array(
        [
            extract_spatial_features(img)
            for img in X
        ]
    )


    print(
        "Original:",
        X.shape
    )


    print(
        "Spatial features:",
        spatial_X.shape
    )


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    np.savez_compressed(
        OUTPUT_PATH,
        X=spatial_X,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
