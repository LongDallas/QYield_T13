import numpy as np
import perceval as pcvl

from perceval.algorithm import Sampler


def run(theta):

    circuit = pcvl.Circuit(2)


    # First beam splitter
    circuit.add(
        (0,1),
        pcvl.BS()
    )


    # Phase encoding
    circuit.add(
        0,
        pcvl.PS(
            phi=theta
        )
    )


    # Second beam splitter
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


    for theta in [
        0,
        0.5,
        1.0,
        2.0
    ]:

        print(
            "theta =",
            theta
        )

        print(
            run(theta)
        )
