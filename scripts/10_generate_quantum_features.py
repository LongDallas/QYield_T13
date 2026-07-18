from pathlib import Path

import numpy as np
import perceval as pcvl
from perceval.algorithm import Sampler


INPUT_PATH = Path(
    "processed/quantum_features.npz"
)

OUTPUT_PATH = Path(
    "processed/quantum_encoded_features.npz"
)


def build_circuit(features):

    circuit = pcvl.Circuit(4)

    # Encoding feature vào phase

    for i, value in enumerate(features):

        phase = float(value) * np.pi

        circuit.add(
            i,
            pcvl.PS(
                phi=phase
            )
        )


    # Interference layers

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )

    circuit.add(
        (1,2),
        pcvl.BS()
    )

    return circuit



def encode_one_sample(features):

    circuit = build_circuit(
        features
    )

    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            "|1,1,1,1>"
        )
    )


    sampler = Sampler(
        processor
    )


    result = sampler.probs()


    probabilities = result["results"]


    # Sort state để vector cố định

    vector = []

    for state in sorted(
        probabilities,
        key=str
    ):

        vector.append(
            probabilities[state]
        )


    return np.array(vector)



def main():

    data = np.load(
        INPUT_PATH
    )


    X = data["X"]
    y = data["y"]


    quantum_vectors = []


    total = len(X)


    for index, feature in enumerate(X):

        vector = encode_one_sample(
            feature
        )

        quantum_vectors.append(
            vector
        )


        if (index+1) % 100 == 0:

            print(
                f"Processed "
                f"{index+1}/{total}"
            )


    quantum_X = np.array(
        quantum_vectors
    )


    print(
        "\nQuantum encoded shape:"
    )

    print(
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
