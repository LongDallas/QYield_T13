import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


INPUT_PATH = (
    "processed/quantum_input_4d.npz"
)

OUTPUT_PATH = (
    "processed/deep_two_photon_features.npz"
)



def build_circuit(x, theta):

    circuit = pcvl.Circuit(4)


    # =====================
    # Layer 1: interference
    # =====================

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # =====================
    # Data encoding
    # =====================

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    # =====================
    # Trainable layer 1
    # =====================

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    # =====================
    # Layer 2 interference
    # =====================

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # =====================
    # Trainable layer 2
    # =====================

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i+4])
            )
        )


    # =====================
    # Final mixing
    # =====================

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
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
        pcvl.BasicState(
            "|1,1,0,0>"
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


    return np.array(feature)



def main():

    data=np.load(
        INPUT_PATH
    )


    X=data["X"]
    y=data["y"]


    theta=np.array(
        [
            0.1,
            0.2,
            0.3,
            0.4,

            0.5,
            0.6,
            0.7,
            0.8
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

