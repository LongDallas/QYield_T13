import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_PATH = "processed/quantum_input_features.npz"

OUTPUT_PATH = "processed/variational_quantum_features.npz"



def build_circuit(x, theta):

    circuit = pcvl.Circuit(2)


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        0,
        pcvl.PS(
            phi=float(x[0])
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(x[1])
        )
    )


    circuit.add(
        0,
        pcvl.PS(
            phi=float(theta[0])
        )
    )

    circuit.add(
        1,
        pcvl.PS(
            phi=float(theta[1])
        )
    )


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x, theta):

    circuit = build_circuit(
        x,
        theta
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState("|1,0>")
    )


    sampler = Sampler(
        processor
    )


    probs = sampler.probs()["results"]


    # luôn cố định 2 feature

    p01 = 0.0
    p10 = 0.0


    for state, value in probs.items():

        if str(state) == "|0,1>":
            p01 = value

        if str(state) == "|1,0>":
            p10 = value


    return np.array(
        [
            p01,
            p10
        ]
    )



def main():

    data=np.load(
        INPUT_PATH
    )


    X=data["X"]
    y=data["y"]


    theta=np.array(
        [
            0.1,
            0.2
        ]
    )


    quantum_X=[]


    for i,x in enumerate(X):

        quantum_X.append(
            quantum_feature(
                x,
                theta
            )
        )


        if (i+1)%100==0:
            print(
                f"Processed {i+1}/{len(X)}"
            )


    quantum_X=np.array(
        quantum_X
    )


    print(
        "Quantum feature shape:",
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
