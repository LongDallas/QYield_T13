from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DATA_PATH = Path("processed/wm811k_3class_16x16.npz")
OUTPUT_PATH = Path("splits/fixed_splits_seed42.json")

SEED = 42
VALIDATION_PER_CLASS = 50
TEST_PER_CLASS = 100
FEW_SHOT_LEVELS = [5, 10, 20]


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATA_PATH}. "
            "Hãy chạy scripts/02_build_subset.py trước."
        )

    data = np.load(DATA_PATH)
    y = data["y"]

    rng = np.random.default_rng(SEED)

    split_data = {
        "seed": SEED,
        "validation_indices": [],
        "test_indices": [],
        "train_indices": {},
    }

    train_pools: dict[int, list[int]] = {}

    for class_number in sorted(np.unique(y)):
        indexes = np.where(y == class_number)[0]
        indexes = rng.permutation(indexes)

        required = (
            TEST_PER_CLASS
            + VALIDATION_PER_CLASS
            + max(FEW_SHOT_LEVELS)
        )

        if len(indexes) < required:
            raise ValueError(
                f"Class {class_number} chỉ có {len(indexes)} mẫu, "
                f"nhưng cần ít nhất {required}."
            )

        test_indices = indexes[:TEST_PER_CLASS]

        validation_start = TEST_PER_CLASS
        validation_end = TEST_PER_CLASS + VALIDATION_PER_CLASS

        validation_indices = indexes[
            validation_start:validation_end
        ]

        train_pool = indexes[validation_end:]

        split_data["test_indices"].extend(
            test_indices.tolist()
        )

        split_data["validation_indices"].extend(
            validation_indices.tolist()
        )

        train_pools[int(class_number)] = train_pool.tolist()

    # Nested few-shot splits:
    # 5 mẫu nằm trong tập 10; tập 10 nằm trong tập 20.
    for samples_per_class in FEW_SHOT_LEVELS:
        train_indices: list[int] = []

        for class_number in sorted(train_pools):
            train_indices.extend(
                train_pools[class_number][:samples_per_class]
            )

        split_data["train_indices"][
            str(samples_per_class)
        ] = train_indices

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            split_data,
            file,
            indent=2,
        )

    print(f"Đã lưu: {OUTPUT_PATH}")
    print(
        "Validation:",
        len(split_data["validation_indices"]),
    )
    print(
        "Test:",
        len(split_data["test_indices"]),
    )

    for level, indexes in split_data["train_indices"].items():
        print(
            f"Train {level} mẫu/class:",
            len(indexes),
        )

    test_set = set(split_data["test_indices"])
    validation_set = set(
        split_data["validation_indices"]
    )
    train_set = set(
        split_data["train_indices"]["20"]
    )

    assert test_set.isdisjoint(validation_set)
    assert test_set.isdisjoint(train_set)
    assert validation_set.isdisjoint(train_set)

    train_5 = set(split_data["train_indices"]["5"])
    train_10 = set(split_data["train_indices"]["10"])
    train_20 = set(split_data["train_indices"]["20"])

    assert train_5.issubset(train_10)
    assert train_10.issubset(train_20)

    print("Kiểm tra leakage: PASS")
    print("Kiểm tra nested few-shot splits: PASS")


if __name__ == "__main__":
    main()
