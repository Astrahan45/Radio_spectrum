
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from src.signal_generator import generate_psk


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="IQ Modulation Classifier",
    page_icon="📡",
    layout="wide"
)

MODULATIONS = {
    0: "BPSK",
    1: "QPSK",
    2: "8PSK"
}

DATASET_PATH = Path("src/data/modulation_dataset.npz")


# =====================================================
# FUNCTIONS
# =====================================================

def load_dataset():

    if not DATASET_PATH.exists():
        return None

    data = np.load(DATASET_PATH)

    return {
        "X": data["X"],
        "y": data["y"],
        "snr": data["snr"]
    }


def plot_iq_time(signal):

    fig, ax = plt.subplots(figsize=(12, 4))

    time = np.arange(len(signal))

    ax.plot(time, signal.real, label="I", linewidth=1)
    ax.plot(time, signal.imag, label="Q", linewidth=1)

    ax.set_title("IQ Signal - Time Domain")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

    return fig


def plot_constellation(signal):

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(
        signal.real,
        signal.imag,
        s=12,
        alpha=0.6
    )

    ax.set_title("IQ Constellation")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.grid(True)
    ax.axis("equal")

    return fig


def plot_spectrum(signal):

    fig, ax = plt.subplots(figsize=(12, 4))

    window = np.hanning(len(signal))

    spectrum = np.fft.fftshift(
        np.fft.fft(signal * window)
    )

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(len(signal))
    )

    magnitude_db = 20 * np.log10(
        np.abs(spectrum) + 1e-12
    )

    ax.plot(frequencies, magnitude_db)

    ax.set_title("Signal Spectrum")
    ax.set_xlabel("Normalized Frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True)

    return fig


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("📡 IQ Modulation Classifier")

st.markdown(
    "Digital modulation signal generation and dataset visualization."
)

tab1, tab2 = st.tabs([
    "Signal Generator",
    "Dataset Explorer"
])


# =====================================================
# TAB 1 - SIGNAL GENERATOR
# =====================================================

with tab1:

    st.header("IQ Signal Generator")

    col1, col2 = st.columns(2)

    with col1:

        modulation = st.selectbox(
            "Modulation",
            ["BPSK", "QPSK", "8PSK"]
        )

        num_symbols = st.number_input(
            "Number of symbols",
            min_value=16,
            max_value=4096,
            value=128
        )

        samples_per_symbol = st.selectbox(
            "Samples per symbol",
            [4, 8, 16, 32],
            index=1
        )

    with col2:

        snr_db = st.slider(
            "SNR (dB)",
            min_value=-10,
            max_value=30,
            value=10
        )

        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=42
        )

    if st.button("Generate IQ Signal"):

        signal, bits = generate_psk(
            modulation=modulation,
            num_symbols=int(num_symbols),
            samples_per_symbol=int(samples_per_symbol),
            snr_db=float(snr_db),
            seed=int(seed)
        )

        st.session_state["generated_signal"] = signal
        st.session_state["generated_bits"] = bits
        st.session_state["generated_modulation"] = modulation

    if "generated_signal" in st.session_state:

        signal = st.session_state["generated_signal"]

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric("Modulation", st.session_state["generated_modulation"])
        col2.metric("Samples", len(signal))
        col3.metric("Signal Power", f"{np.mean(np.abs(signal)**2):.4f}")

        st.pyplot(plot_constellation(signal))
        st.pyplot(plot_iq_time(signal))
        st.pyplot(plot_spectrum(signal))


# =====================================================
# TAB 2 - DATASET EXPLORER
# =====================================================

with tab2:

    st.header("Dataset Explorer")

    dataset = load_dataset()

    if dataset is None:

        st.warning(
            "Dataset not found. Run: python -m src.dataset_generator"
        )

    else:

        X = dataset["X"]
        y = dataset["y"]
        snr = dataset["snr"]

        st.success("Dataset loaded successfully!")

        # Dataset overview

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Signals", len(X))
        col2.metric("IQ Channels", X.shape[1])
        col3.metric("Samples / Signal", X.shape[2])
        col4.metric("Classes", len(np.unique(y)))

        st.divider()

        # Signal selection

        sample_index = st.slider(
            "Select signal index",
            min_value=0,
            max_value=len(X) - 1,
            value=0
        )

        selected_signal = (
            X[sample_index, 0] +
            1j * X[sample_index, 1]
        )

        selected_label = int(y[sample_index])
        selected_modulation = MODULATIONS[selected_label]
        selected_snr = float(snr[sample_index])

        st.subheader("Selected Signal")

        col1, col2, col3 = st.columns(3)

        col1.metric("Modulation", selected_modulation)
        col2.metric("SNR", f"{selected_snr:.2f} dB")
        col3.metric("Signal Index", sample_index)

        # Visualization

        st.subheader("Time Domain")

        st.pyplot(plot_iq_time(selected_signal))

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Constellation")
            st.pyplot(plot_constellation(selected_signal))

        with col2:

            st.subheader("Frequency Spectrum")
            st.pyplot(plot_spectrum(selected_signal))

        # Class distribution

        st.divider()

        st.subheader("Dataset Class Distribution")

        class_counts = [
            np.sum(y == label)
            for label in MODULATIONS
        ]

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            list(MODULATIONS.values()),
            class_counts
        )

        ax.set_ylabel("Number of signals")
        ax.set_title("Modulation Distribution")
        ax.grid(axis="y")

        st.pyplot(fig)

        # SNR distribution

        st.subheader("SNR Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        for label, name in MODULATIONS.items():

            ax.hist(
                snr[y == label],
                bins=30,
                alpha=0.5,
                label=name
            )

        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Number of signals")
        ax.set_title("SNR Distribution by Modulation")
        ax.legend()
        ax.grid(True)

        st.pyplot(fig)
