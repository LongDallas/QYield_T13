from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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


def unwrap_value(value: Any) -> str:
    while isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return ""
        value = value[0]

    if isinstance(value, bytes):
        return value.decode("latin1", errors="replace").strip()

    return str(value).strip()


def find_pickle_file() -> Path:
    files = list(Path("data/wm811k").rglob("*.pkl"))

    if not files:
        raise FileNotFoundError(
            "Không tìm thấy file .pkl trong data/wm811k."
        )

    return files[0]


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
            f"File không chứa DataFrame. Kiểu nhận được: {type(dataframe)}"
        )

    return dataframe


def main() -> None:
    dataset_path = find_pickle_file()
    print(f"Đang đọc: {dataset_path}")

    dataframe = load_legacy_pickle(dataset_path)

    print("\nĐọc dataset thành công.")
    print("\nSố wafer:", len(dataframe))
    print("\nCác cột:", dataframe.columns.tolist())

    if "failureType" in dataframe.columns:
        labels = dataframe["failureType"].apply(unwrap_value)

        print("\nSố lượng từng nhãn:")
        print(labels.value_counts(dropna=False))

    if "waferMap" in dataframe.columns:
        first_map = np.asarray(dataframe.iloc[0]["waferMap"])

        print("\nWafer đầu tiên:")
        print("Shape:", first_map.shape)
        print("Các giá trị:", np.unique(first_map))


if __name__ == "__main__":
    main()
