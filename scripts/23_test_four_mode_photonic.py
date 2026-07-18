import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler



def build_circuit(x, theta):

    circuit = pcvl.Circuit(4)


    # ===================
    # Input mixing
    # ===================

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # ===================
    # Data encoding
    # ===================

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(x[i])
            )
        )


    # ===================
    # Trainable layer
    # ===================

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    # ===================
    # Final interference
    # ===================

    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



def quantum_feature(x,theta):

    circuit=build_circuit(
        x,
        theta
    )


    processor=pcvl.Processor(
        "SLOS",
        circuit
    )


    # 1 photon ở mode đầu

    processor.with_input(
        pcvl.BasicState(
            "|1,0,0,0>"
        )
    )


    sampler=Sampler(
        processor
    )


    probs=sampler.probs()["results"]


    feature=[]


    for state in sorted(
        probs,
        key=str
    ):

        feature.append(
            probs[state]
        )


    return np.array(feature)



if __name__=="__main__":


    x1=np.array(
        [
            0.1,
            0.2,
            0.3,
            0.4
        ]
    )


    x2=np.array(
        [
            1.0,
            1.2,
            0.5,
            2.0
        ]
    )


    theta=np.array(
        [
            0.1,
            0.2,
            0.3,
            0.4
        ]
    )


    print("x1")
    print(
        quantum_feature(
            x1,
            theta
        )
    )


    print("\nx2")
    print(
        quantum_feature(
            x2,
            theta
        )
    )
