import perceval as pcvl
from perceval.algorithm import Sampler


def main():

    print("Creating photonic circuit...")

    # Beam splitter
    circuit = pcvl.BS()

    # Simulator
    processor = pcvl.Processor(
        "SLOS",
        circuit
    )

    # Two photons input
    processor.with_input(
        pcvl.BasicState("|1,1>")
    )

    sampler = Sampler(processor)

    probabilities = sampler.probs()

    print("\nMeasurement probabilities:")
    print(probabilities["results"])


if __name__ == "__main__":
    main()
