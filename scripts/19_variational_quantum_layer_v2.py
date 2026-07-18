import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler



def build_variational_circuit(x, theta):

    circuit = pcvl.Circuit(2)


    # =====================
    # Interferometer start
    # =====================

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    # =====================
    # Data encoding
    # =====================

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


    # =====================
    # Trainable layer
    # =====================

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


    # =====================
    # Interference output
    # =====================

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x, theta):

    circuit = build_variational_circuit(
        x,
        theta
    )


    processor = pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            "|1,0>"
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



if __name__ == "__main__":


    # 2 wafer features

    x1=np.array(
        [
            -0.348,
            0.925
        ]
    )


    x2=np.array(
        [
            2.495,
            -1.576
        ]
    )


    theta1=np.array(
        [
            0.1,
            0.2
        ]
    )


    theta2=np.array(
        [
            1.0,
            2.0
        ]
    )


    print("x1 theta1")
    print(
        quantum_feature(
            x1,
            theta1
        )
    )


    print("\nx2 theta1")
    print(
        quantum_feature(
            x2,
            theta1
        )
    )


    print("\nx1 theta2")
    print(
        quantum_feature(
            x1,
            theta2
        )
    )
