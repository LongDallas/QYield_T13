from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path("processed/wm811k_3class_16x16.npz")


def main() -> None:
    data = np.load(DATA_PATH)

    x = data["X"]
    y = data["y"]
    class_names = data["class_names"]

    figure, axes = plt.subplots(
        nrows=3,
        ncols=5,
        figsize=(10, 6),
    )

    for class_number in range(3):
        indexes = np.where(y == class_number)[0][:5]

        for column, index in enumerate(indexes):
            defect_map = x[index, 1]

            axes[class_number, column].imshow(
                defect_map,
                cmap="gray",
                interpolation="nearest",
            )

            axes[class_number, column].axis("off")

            if column == 0:
                axes[class_number, column].set_title(
                    str(class_names[class_number])
                )

    figure.suptitle("WM-811K — defect masks 16x16")
    figure.tight_layout()

    output_path = Path("results/wafer_examples.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    print(f"Đã lưu: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
