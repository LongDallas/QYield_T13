import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


def build_circuit(x, theta):

    circuit = pcvl.Circuit(2)

    # Encode data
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


    # Interferometer

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    # Trainable theta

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



def quantum_layer(x, theta):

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


    theta=np.array(
        [
            0.1,
            0.2
        ]
    )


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


    x3=np.array(
        [
            -0.540,
            1.352
        ]
    )


    print("Input 1")
    print(
        quantum_layer(
            x1,
            theta
        )
    )


    print("Input 2")
    print(
        quantum_layer(
            x2,
            theta
        )
    )


    print("Input 3")
    print(
        quantum_layer(
            x3,
            theta
        )
    )
