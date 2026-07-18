import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)

OUTPUT_PATH = (
    "processed/multi_encoding_quantum_features.npz"
)


INPUT_STATES = [
    "|1,1,0,0>",
    "|1,0,1,0>",
    "|1,0,0,1>"
]


def build_circuit(x):

    circuit = pcvl.Circuit(4)


    # interference layer

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # data encoding

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    # output mixing

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x, input_state):


    circuit = build_circuit(x)


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            input_state
        )
    )


    sampler = Sampler(
        processor
    )


    probs = sampler.probs()["results"]


    feature=[]


    for state in sorted(
        probs,
        key=str
    ):

        feature.append(
            probs[state]
        )


    return feature



def main():

    data=np.load(
        INPUT_PATH
    )


    X=data["X"]
    y=data["y"]


    quantum_X=[]


    for idx,x in enumerate(X):

        sample=[]


        for state in INPUT_STATES:

            sample.extend(
                quantum_feature(
                    x,
                    state
                )
            )


        quantum_X.append(
            sample
        )


        if (idx+1)%100==0:
            print(
                f"Processed {idx+1}/{len(X)}"
            )


    quantum_X=np.array(
        quantum_X
    )


    print(
        "Quantum shape:",
        quantum_X.shape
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


if __name__=="__main__":
    main()
