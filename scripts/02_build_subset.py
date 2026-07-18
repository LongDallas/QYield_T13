from __future__ import annotations

import gc
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


OUTPUT_SIZE = 16
MAX_PER_CLASS = 1_000
RANDOM_SEED = 42

SELECTED_CLASSES = {
    "center": 0,
    "edge-ring": 1,
    "scratch": 2,
}


def install_legacy_pandas_aliases() -> None:
    import pandas.core.indexes.base as indexes_base
    import pandas.core.indexes.range as indexes_range

    legacy_indexes = types.ModuleType("pandas.indexes")
    legacy_indexes.Index = pd.Index
    legacy_indexes.RangeIndex = pd.RangeIndex

    sys.modules["pandas.indexes"] = legacy_indexes
    sys.modules["pandas.indexes.base"] = indexes_base
    sys.modules["pandas.indexes.range"] = indexes_range

    legacy_numeric = types.ModuleType("pandas.indexes.numeric")
    legacy_numeric.Int64Index = pd.Index
    legacy_numeric.UInt64Index = pd.Index
    legacy_numeric.Float64Index = pd.Index

    sys.modules["pandas.indexes.numeric"] = legacy_numeric


def load_legacy_pickle(path: Path) -> pd.DataFrame:
    install_legacy_pandas_aliases()

    with path.open("rb") as file:
        dataframe = pickle.load(
            file,
            fix_imports=True,
            encoding="latin1",
        )

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            f"File không chứa DataFrame. Nhận được: {type(dataframe)}"
        )

    return dataframe


def unwrap_value(value: Any) -> str:
    while isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return ""
        value = value[0]

    if isinstance(value, bytes):
        value = value.decode("latin1", errors="replace")

    return str(value).strip().lower()


def find_pickle_file() -> Path:
    files = list(Path("data/wm811k").rglob("*.pkl"))

    if not files:
        raise FileNotFoundError(
            "Không tìm thấy file .pkl trong data/wm811k."
        )

    return files[0]


def pad_to_square(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    size = max(height, width)

    square = np.zeros(
        (size, size),
        dtype=mask.dtype,
    )

    top = (size - height) // 2
    left = (size - width) // 2

    square[
        top:top + height,
        left:left + width,
    ] = mask

    return square


def resize_binary_mask(mask: np.ndarray) -> np.ndarray:
    square_mask = pad_to_square(mask)

    image = Image.fromarray(
        square_mask.astype(np.uint8) * 255
    )

    image = image.resize(
        (OUTPUT_SIZE, OUTPUT_SIZE),
        resample=Image.Resampling.NEAREST,
    )

    result = np.asarray(image)

    return (result > 127).astype(np.float32)


def preprocess_wafer(wafer_map: np.ndarray) -> np.ndarray:
    wafer_map = np.asarray(wafer_map)

    wafer_mask = wafer_map > 0
    defect_mask = wafer_map == 2

    wafer_channel = resize_binary_mask(wafer_mask)
    defect_channel = resize_binary_mask(defect_mask)

    return np.stack(
        [wafer_channel, defect_channel],
        axis=0,
    )


def main() -> None:
    dataset_path = find_pickle_file()

    print(f"Đang đọc: {dataset_path}")
    dataframe = load_legacy_pickle(dataset_path)

    required_columns = {"waferMap", "failureType"}
    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise KeyError(
            f"Thiếu các cột: {sorted(missing_columns)}"
        )

    dataframe = dataframe[
        ["waferMap", "failureType"]
    ].copy()

    dataframe["label"] = dataframe[
        "failureType"
    ].apply(unwrap_value)

    print("\nSố mẫu của ba lớp trước khi lấy subset:")

    for class_name in SELECTED_CLASSES:
        count = int(
            (dataframe["label"] == class_name).sum()
        )
        print(f"{class_name}: {count}")

    dataframe = dataframe[
        dataframe["label"].isin(SELECTED_CLASSES)
    ].copy()

    selected_parts = []

    for class_name in SELECTED_CLASSES:
        class_rows = dataframe[
            dataframe["label"] == class_name
        ]

        sample_count = min(
            MAX_PER_CLASS,
            len(class_rows),
        )

        sampled_rows = class_rows.sample(
            n=sample_count,
            random_state=RANDOM_SEED,
        )

        selected_parts.append(sampled_rows)

        print(
            f"Đã chọn {sample_count} mẫu cho {class_name}"
        )

    subset = pd.concat(
        selected_parts,
        ignore_index=True,
    )

    del dataframe
    gc.collect()

    images: list[np.ndarray] = []
    labels: list[int] = []

    total = len(subset)

    for row_number, row in subset.iterrows():
        processed_image = preprocess_wafer(
            row["waferMap"]
        )

        label_number = SELECTED_CLASSES[
            row["label"]
        ]

        images.append(processed_image)
        labels.append(label_number)

        if (row_number + 1) % 100 == 0:
            print(
                f"Đã xử lý {row_number + 1}/{total}"
            )

    x = np.stack(images).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)

    output_path = Path(
        "processed/wm811k_3class_16x16.npz"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        X=x,
        y=y,
        class_names=np.asarray(
            ["center", "edge-ring", "scratch"]
        ),
    )

    print("\nHoàn tất tạo subset.")
    print(f"File: {output_path}")
    print(f"X shape: {x.shape}")
    print(f"y shape: {y.shape}")

    unique_labels, counts = np.unique(
        y,
        return_counts=True,
    )

    print("\nPhân bố nhãn:")

    for label_number, count in zip(
        unique_labels,
        counts,
    ):
        print(
            f"{label_number}: {count} mẫu"
        )


if __name__ == "__main__":
    main()
