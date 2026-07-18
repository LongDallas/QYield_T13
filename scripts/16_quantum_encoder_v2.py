from pathlib import Path

import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_PATH = Path(
    "processed/quantum_input_features.npz"
)

OUTPUT_PATH = Path(
    "processed/quantum_encoded_features_v2.npz"
)



def build_circuit(features):

    circuit = pcvl.Circuit(2)


    # Encode two LDA features
    phi1 = float(features[0]) * np.pi
    phi2 = float(features[1]) * np.pi


    circuit.add(
        0,
        pcvl.PS(phi=phi1)
    )

    circuit.add(
        1,
        pcvl.PS(phi=phi2)
    )


    # interference

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    return circuit



def encode_sample(features):

    circuit = build_circuit(
        features
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    # single photon input

    processor.with_input(
        pcvl.BasicState(
            "|1,0>"
        )
    )


    sampler = Sampler(
        processor
    )


    result = sampler.probs()


    probs = result["results"]


    vector=[]


    for state in sorted(
        probs,
        key=str
    ):
        vector.append(
            probs[state]
        )


    return np.array(vector)



def main():

    data=np.load(
        INPUT_PATH
    )

    X=data["X"]
    y=data["y"]


    quantum=[]


    for i,x in enumerate(X):

        quantum.append(
            encode_sample(x)
        )


        if (i+1)%100==0:
            print(
                f"{i+1}/{len(X)}"
            )


    quantum=np.array(
        quantum
    )


    print(
        "Quantum shape:",
        quantum.shape
    )


    np.savez_compressed(
        OUTPUT_PATH,
        X=quantum,
        y=y
    )


    print(
        "Saved:",
        OUTPUT_PATH
    )


if __name__=="__main__":
    main()
