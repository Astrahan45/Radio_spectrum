import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.signal_generator import generate_psk


def main():

    modulation = ["BPSK", "QPSK", "8PSK"]

    num_symbols = 128
    samples_per_symbol = 8
    snr_db = 15

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(
        3,2,
        figsize=(14,12)
    )


    for row, modulation in enumerate(modulation):

        signal, bits = generate_psk(
            modulation=modulation,
            num_symbol=num_symbols,
            samples_per_symbol=samples_per_symbol,
            snr_db=snr_db,
            seed=42
        )

        #Sample once per symbol, at the symbol center
        constellation_samples = signal [
            samples_per_symbol // 2 ::samples_per_symbol
        ]

        #IQ constellation

        axes[row,0].scatter(
            constellation_samples.real,
            constellation_samples.imag,
            s=18,
            alpha=0.7

        )

        axes[row,0].set_title(
            f"{modulation} - IQ Constellation"
        )

        axes[row,0].set_xlabel("In-phase (I)")
        axes[row,0].set_ylabel("Quadrature (Q)")
        axes[row,0].grid(True)
        axes[row,0].axis("equal")


        #Time-domain rerpesentation

        samples = np.arange(200)


        axes[row,1].plot(
            samples,
            signal.real[:200],
            label="I"
        )

        axes[row,1].plot(
            samples,
            signal.imag[:200],
            label="Q",
            alpha=0.7
        )

        axes[row,1].set_title(
            f"{modulation} - IQ Time Domain"
        )

        axes[row, 1].set_xlabel("Sample")
        axes[row, 1].set_ylabel("Amplitude")
        axes[row, 1].legend()
        axes[row, 1].grid(True)

    plt.tight_layout()

    plt.savefig(
        output_dir / "constellations.png",
        dpi=150
    )

    plt.show()


if __name__ == "__main__":
    main() 
