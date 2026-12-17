
import numpy as np
from pathlib import Path

DATASET_PATH = Path("src/data/modulation_dataset.npz")

# Load dataset
data = np.load(DATASET_PATH)

X = data["X"]
y = data["y"]
snr = data["snr"]

MODULATIONS = {
    0: "BPSK",
    1: "QPSK",
    2: "8PSK"
}

print("\n========== DATASET INFORMATION ==========")

print(f"File: {DATASET_PATH}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"SNR shape: {snr.shape}")

print(f"\nData type: {X.dtype}")
print(f"File size: {DATASET_PATH.stat().st_size / (1024**2):.2f} MB")

print("\n========== CLASS DISTRIBUTION ==========")

for label, name in MODULATIONS.items():
    count = np.sum(y == label)
    percentage = count / len(y) * 100

    print(f"{name}: {count} samples ({percentage:.2f}%)")

print("\n========== SNR STATISTICS ==========")

print(f"Minimum: {snr.min():.2f} dB")
print(f"Maximum: {snr.max():.2f} dB")
print(f"Mean: {snr.mean():.2f} dB")
print(f"Standard deviation: {snr.std():.2f} dB")

print("\n========== SIGNAL ANALYSIS ==========")

sample_index = 0

print(f"Selected sample: {sample_index}")
print(f"Modulation: {MODULATIONS[y[sample_index]]}")
print(f"SNR: {snr[sample_index]:.2f} dB")

print(f"I channel shape: {X[sample_index, 0].shape}")
print(f"Q channel shape: {X[sample_index, 1].shape}")

print(f"\nFirst 10 I samples:\n{X[sample_index, 0, :10]}")
print(f"\nFirst 10 Q samples:\n{X[sample_index, 1, :10]}")
