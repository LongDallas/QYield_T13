import perceval as pcvl
from perceval.algorithm import Sampler


def main() -> None:
    circuit = pcvl.BS()

    processor = pcvl.Processor(
        "SLOS",
        circuit,
    )

    processor.with_input(
        pcvl.BasicState("|1,1>")
    )

    sampler = Sampler(processor)
    result = sampler.probs()

    print("Perceval chạy thành công.")
    print(result["results"])


if __name__ == "__main__":
    main()
