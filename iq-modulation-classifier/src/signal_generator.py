import numpy as np

MODULATION_ORDERS = {
    "BPSK":2,
    "QPSK":4,
    "8PSK":8
}

def generate_psk(
        modulation: str,
        num_symbols: int = 128,
        samples_per_symbol: int = 8,
        snr_db: float | None = None,
        seed: int | None = None,
):
    """
    Generate a complex baseband M-PSK signal. 
    """

    if modulation not in MODULATION_ORDERS:
        raise ValueError(f"Unsupported modulation: {modulation}")

    if num_symbols <= 0 or samples_per_symbol <=0:
        raise ValueError("Symbol and sample counts must be positive.")

    rng = np.random.default_rng(seed)

    M = MODULATION_ORDERS[modulation]
    bits_per_symbol = int(np.log2(M))

    #Geenrate radnom information bits

    bits = rng.integers(0,2,size=num_symbols * bits_per_symbol)

    #Group bits into symbols
    bit_group = bits.reshape(num_symbols, bits_per_symbol)

    weight = 2 ** np.arange(bits_per_symbol -1, -1, -1)
    symbol_indices = bit_group @ weight

    #M-PSK modulation

    phase = 2 * np.pi * symbol_indices / M
    symbols = np.exp(1j * phase)


    #Rectangualt pulse shaping
    signal = np.repeat(symbols, samples_per_symbol)

    #AWGN noise
    if snr_db is not None:

        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear = 10 ** (snr_db / 10)

        noise_power = signal_power / snr_linear

        noise = np.sqrt(noise_power / 2) * (
            rng.standard_normal(signal.shape)
            + 1j * rng.standard_normal(signal.shape)
        )

        signal = signal + noise

    return signal.astype(np.complex64), bits

