import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler



def run(x):

    circuit = pcvl.Circuit(2)


    # Input interference

    circuit.add(
        (0,1),
        pcvl.BS()
    )


    # Data encoding

    circuit.add(
        0,
        pcvl.PS(
            phi=float(x)
        )
    )


    # Output interference

    circuit.add(
        (0,1),
        pcvl.BS()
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


    return sampler.probs()["results"]



if __name__ == "__main__":


    for x in [
        0,
        0.5,
        1.0,
        2.0
    ]:

        print(
            "x =",
            x
        )

        print(
            run(x)
        )
