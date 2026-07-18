from pathlib import Path

import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_PATH = Path(
    "processed/spatial_quantum_features.npz"
)

OUTPUT_PATH = Path(
    "processed/qcnn_features.npz"
)


def quantum_conv(a, b):

    circuit = pcvl.Circuit(2)

    # Data encoding
    circuit.add(
        0,
        pcvl.PS(
            phi=float(a) * np.pi
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(b) * np.pi
        )
    )


    # Quantum convolution
    circuit.add(
        (0, 1),
        pcvl.BS()
    )

    return circuit



def run_block(features):

    outputs = []


    pairs = [
        (0,1),
        (2,3),
        (4,5),
        (6,7)
    ]


    for a,b in pairs:

        circuit = quantum_conv(
            features[a],
            features[b]
        )


        processor = pcvl.Processor(
            "SLOS",
            circuit
        )


        processor.with_input(
            pcvl.BasicState(
                "|1,1>"
            )
        )


        sampler = Sampler(
            processor
        )


        result = sampler.probs()


        probs = result["results"]


        # GIỮ LẠI TOÀN BỘ PHOTON PROBABILITY
        for state in sorted(
            probs,
            key=str
        ):
            outputs.append(
                probs[state]
            )


    return np.array(outputs)



def main():

    data = np.load(
        INPUT_PATH
    )


    X = data["X"]
    y = data["y"]


    quantum_features = []


    for i, x in enumerate(X):

        quantum_features.append(
            run_block(x)
        )


        if (i+1) % 100 == 0:
            print(
                f"{i+1}/{len(X)}"
            )


    quantum_features = np.array(
        quantum_features
    )


    print(
        "QCNN features shape:",
        quantum_features.shape
    )


    np.savez_compressed(
        OUTPUT_PATH,
        X=quantum_features,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
