from pathlib import Path
import json

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    classification_report,
)


DATA_PATH = Path(
    "processed/quantum_encoded_features.npz"
)

SPLIT_PATH = Path(
    "splits/fixed_splits_seed42.json"
)


def main():

    data = np.load(DATA_PATH)

    X = data["X"]
    y = data["y"]


    with open(
        SPLIT_PATH,
        "r"
    ) as file:

        splits = json.load(file)



    for shots in [5,10,20]:

        print("\n===================")
        print(
            f"{shots}-shot quantum model"
        )
        print("===================")


        train_idx = splits[
            "train_indices"
        ][str(shots)]


        test_idx = splits[
            "test_indices"
        ]


        X_train = X[train_idx]
        y_train = y[train_idx]


        X_test = X[test_idx]
        y_test = y[test_idx]



        model = LogisticRegression(
            max_iter=1000
        )


        model.fit(
            X_train,
            y_train
        )


        prediction = model.predict(
            X_test
        )


        macro_f1 = f1_score(
            y_test,
            prediction,
            average="macro"
        )


        balanced = balanced_accuracy_score(
            y_test,
            prediction
        )


        print(
            "Macro F1:",
            macro_f1
        )

        print(
            "Balanced Accuracy:",
            balanced
        )


        print(
            classification_report(
                y_test,
                prediction
            )
        )



if __name__ == "__main__":
    main()
