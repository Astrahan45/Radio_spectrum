import numpy as np
from pathlib import Path

from .signal_generator import generate_psk

MODULATION_LABELS = {"BPSK":0,
                     "QPSK":1,
                     "8PSK":2}

def generator_dataset( 
        samples_per_class: int = 1000,
        num_symbols: int = 128,
        samples_per_symbol: int = 8,
        snr_range: tuple = (-10, 20),
        seed: int = 42,
):
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be positive")

    if num_symbols <= 0 or samples_per_symbol <= 0:
        raise ValueError("Signal dimensions must be positive")

    if snr_range[0] >= snr_range[1]:
        raise ValueError("Invalid SNR range")

    rng = np.random.default_rng(seed)

    X = []
    y = []
    snr_values = []

    for modulation, label in MODULATION_LABELS.items():

        for _ in range(samples_per_class):

            snr_db = rng.uniform(
                snr_range[0],
                snr_range[1]
            )

            signal, _ = generate_psk(
                modulation=modulation,
                num_symbols=num_symbols,
                samples_per_symbol=samples_per_symbol,
                snr_db=snr_db,
                seed=int(rng.integers(0, 2**32 - 1))
            )

            # Convert complex IQ into two real channels
            iq = np.stack(
                [signal.real, signal.imag],
                axis=0
            )

            X.append(iq)
            y.append(label)
            snr_values.append(snr_db)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    snr_values = np.asarray(snr_values, dtype=np.float32)

    # Shuffle dataset
    indices = rng.permutation(len(X))

    X = X[indices]
    y = y[indices]
    snr_values = snr_values[indices]

    return X, y, snr_values


if __name__ == "__main__":

    X, y, snr_values = generator_dataset()

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "modulation_dataset.npz"

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        snr=snr_values
    )

    print("Dataset generated successfully!")
    print(f"Saved to: {output_file}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"SNR shape: {snr_values.shape}")
    print(f"Data type: {X.dtype}")

