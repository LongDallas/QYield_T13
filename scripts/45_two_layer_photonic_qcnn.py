import perceval as pcvl
import numpy as np



# =====================================
# First quantum convolution layer
# =====================================

def conv_layer_4mode(theta):


    circuit = pcvl.Circuit(4)


    # local interaction

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    # trainable phases

    for i in range(4):

        circuit.add(
            i,
            pcvl.PS(
                phi=float(theta[i])
            )
        )


    return circuit



# =====================================
# Quantum pooling
# 4 modes -> 2 logical modes
# =====================================

def pooling_layer():


    circuit = pcvl.Circuit(4)


    # mix neighboring modes

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    circuit.add(
        (2,3),
        pcvl.BS()
    )


    return circuit



# =====================================
# Second convolution
# on reduced representation
# =====================================

def conv_layer_2mode(theta):


    circuit = pcvl.Circuit(2)


    circuit.add(
        (0,1),
        pcvl.BS()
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


    return circuit



# =====================================
# Full QCNN
# =====================================

def build_qcnn(theta1, theta2):


    circuit = pcvl.Circuit(4)


    # layer 1

    conv1 = conv_layer_4mode(
        theta1
    )


    circuit.add(
        0,
        conv1
    )


    # pooling

    pool = pooling_layer()


    circuit.add(
        0,
        pool
    )


    return circuit



# =====================================
# Test
# =====================================

if __name__=="__main__":


    theta1=np.array(
        [
            0.0887,
            0.2636,
            0.2728,
            0.3873
        ]
    )


    theta2=np.array(
        [
            0.2,
            0.4
        ]
    )


    circuit=build_qcnn(
        theta1,
        theta2
    )


    print(
        "QCNN Circuit:"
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


    print("================")

    print(
        processor.probs()
    )
