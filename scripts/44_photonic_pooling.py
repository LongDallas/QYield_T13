import perceval as pcvl
import numpy as np



# =================================
# Quantum convolution layer
# =================================

def quantum_conv(theta):

    circuit = pcvl.Circuit(4)


    circuit.add(
        (0,1),
        pcvl.BS()
    )

    circuit.add(
        (2,3),
        pcvl.BS()
    )


    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    return circuit



# =================================
# Quantum pooling
# =================================

def quantum_pooling():


    circuit = pcvl.Circuit(4)


    # merge information
    # between neighboring modes


    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



# =================================
# Full QCNN block
# =================================

def build_qcnn(theta):


    circuit = pcvl.Circuit(4)


    # convolution

    conv = quantum_conv(
        theta
    )


    circuit.add(
        0,
        conv
    )


    # pooling

    pool = quantum_pooling()


    circuit.add(
        0,
        pool
    )


    return circuit



if __name__=="__main__":


    theta=[
        0.0887,
        0.2636,
        0.2728,
        0.3873
    ]


    circuit=build_qcnn(
        theta
    )


    print(
        circuit
    )


    processor=pcvl.Processor(
        "SLOS",
        circuit
    )


    processor.with_input(
        pcvl.BasicState(
            "|1,1,0,0>"
        )
    )


    print(
        processor.probs()
    )
