import numpy as np
import pytest

from src.signal_generator import generate_psk

@pytest.mark.parametrize("modulation", ["BPSK", "QPSK", "8PSK"])

def test_signal_shape(modulation):
    signal, bits = generate_psk(
        modulation=modulation,
        num_symbols=128,
        samples_per_symbol=8,
        seed=42
    )

    assert signal.shape == (1024,)
    assert bits.ndim == 1

@pytest.mark.parametrize("modulation, expected_bits",
                         [("BPSK", 128),
                          ("QPSK", 256),
                          ("8PSK", 384),])

def test_number_of_information_bits(modulation, expected_bits):
    _, bits = generate_psk(
        modulation=modulation,
        num_symbols=128,
        samples_per_symbol=8,
        seed=42
    )

    assert len(bits) == expected_bits


def test_signal_dtype():
    signal, _ = generate_psk(
        "QPSK",
        num_symbols=128,
        snr_db=None,
        seed=42
    )

    assert signal.dtype == np.complex64


def test_signal_power_without_noise():
    signal, _ = generate_psk(
        "QPSK",
        num_symbols=1000,
        samples_per_symbol=8,
        snr_db=None,
        seed=42
    )

    power = np.mean(np.abs(signal) ** 2)

    assert np.isclose(power, 1.0, atol=1e-6)


def test_reproducibility():
    signal_1, bits_1 = generate_psk("8PSK", seed=42)
    signal_2, bits_2 = generate_psk("8PSK", seed=42)

    assert np.array_equal(signal_1, signal_2)
    assert np.array_equal(bits_1, bits_2)


def test_invalid_modulation():
    with pytest.raises(ValueError):
        generate_psk("16QAM")


def test_invalid_number_of_symbols():
    with pytest.raises(ValueError):
        generate_psk("QPSK", num_symbols=0)


