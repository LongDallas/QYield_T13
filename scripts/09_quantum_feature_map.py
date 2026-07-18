from pathlib import Path

import numpy as np
import perceval as pcvl
from perceval.algorithm import Sampler


DATA_PATH = Path(
    "processed/quantum_features.npz"
)


def build_photonic_circuit(features):

    """
    Encode 4 classical features
    into photonic phases
    """

    circuit = pcvl.Circuit(4)

    for i, value in enumerate(features):

        phase = float(value) * np.pi

        circuit.add(
            i,
            pcvl.PS(
                phi=phase
            )
        )


    # Add interference layers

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



def run_quantum_encoder(features):

    circuit = build_photonic_circuit(
        features
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    # 4 modes, 4 photons
    processor.with_input(
        pcvl.BasicState(
            "|1,1,1,1>"
        )
    )


    sampler = Sampler(
        processor
    )


    result = sampler.probs()

    return result["results"]



def main():

    data = np.load(
        DATA_PATH
    )

    X = data["X"]


    sample = X[0]


    print(
        "Input wafer features:"
    )

    print(sample)


    print(
        "\nRunning photonic circuit..."
    )


    output = run_quantum_encoder(
        sample
    )


    print(
        "\nQuantum measurement:"
    )

    print(output)



if __name__ == "__main__":
    main()
