
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.signal_generator import generate_psk


st.set_page_config(
    page_title="IQ Modulation Classifier",
    page_icon="📡",
    layout="wide"
)


def plot_constellation(signal, samples_per_symbol):
    samples = signal[
        samples_per_symbol // 2::samples_per_symbol
    ]

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        samples.real,
        samples.imag,
        s=22,
        alpha=0.65
    )

    ax.set_title("IQ Constellation")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.grid(True)
    ax.axis("equal")

    return fig


def plot_time_domain(signal, num_samples=200):
    fig, ax = plt.subplots(figsize=(10, 4))

    samples = np.arange(min(num_samples, len(signal)))

    ax.plot(samples, signal.real[:len(samples)], label="I")
    ax.plot(samples, signal.imag[:len(samples)], label="Q", alpha=0.75)

    ax.set_title("IQ Signal - Time Domain")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

    return fig


def plot_spectrum(signal):
    fig, ax = plt.subplots(figsize=(10, 4))

    spectrum = np.fft.fftshift(np.fft.fft(signal))
    frequencies = np.fft.fftshift(
        np.fft.fftfreq(len(signal))
    )

    magnitude_db = 20 * np.log10(
        np.abs(spectrum) / len(signal) + 1e-12
    )

    ax.plot(frequencies, magnitude_db)

    ax.set_title("Normalized Spectrum")
    ax.set_xlabel("Normalized Frequency (cycles/sample)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True)

    return fig


# Application header
st.title("📡 IQ Modulation Classifier")
st.markdown(
    "Signal generation and digital modulation analysis platform"
)

st.divider()


# Sidebar configuration
st.sidebar.header("Signal Configuration")

modulation = st.sidebar.selectbox(
    "Modulation",
    ["BPSK", "QPSK", "8PSK"]
)

num_symbols = st.sidebar.select_slider(
    "Number of symbols",
    options=[64, 128, 256, 512, 1024],
    value=128
)

samples_per_symbol = st.sidebar.select_slider(
    "Samples per symbol",
    options=[2, 4, 8, 16, 32],
    value=8
)

snr_db = st.sidebar.slider(
    "SNR (dB)",
    min_value=-5,
    max_value=30,
    value=15,
    step=1
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=99999,
    value=42
)


generate_button = st.sidebar.button(
    "Generate IQ Signal",
    type="primary",
    use_container_width=True
)


if "signal_data" not in st.session_state:
    st.session_state.signal_data = None


if generate_button:
    signal, bits = generate_psk(
        modulation=modulation,
        num_symbol=num_symbols,
        samples_per_symbol=samples_per_symbol,
        snr_db=snr_db,
        seed=int(seed)
    )

    st.session_state.signal_data = {
        "signal": signal,
        "bits": bits,
        "modulation": modulation,
        "num_symbols": num_symbols,
        "samples_per_symbol": samples_per_symbol,
        "snr_db": snr_db
    }


if st.session_state.signal_data is not None:

    data = st.session_state.signal_data

    signal = data["signal"]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Modulation", data["modulation"])
    col2.metric("IQ Samples", len(signal))
    col3.metric("Information bits", len(data["bits"]))
    col4.metric(
        "Average Power",
        f"{np.mean(np.abs(signal)**2):.4f}"
    )

    st.divider()

    # Visualizations
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("IQ Constellation")
        st.pyplot(
            plot_constellation(
                signal,
                data["samples_per_symbol"]
            )
        )

    with col2:
        st.subheader("Time Domain")
        st.pyplot(plot_time_domain(signal))

    st.subheader("Frequency Domain")
    st.pyplot(plot_spectrum(signal))

    # Signal information
    with st.expander("Signal technical information"):
        st.write("Modulation:", data["modulation"])
        st.write("Number of symbols:", data["num_symbols"])
        st.write("Samples per symbol:", data["samples_per_symbol"])
        st.write("SNR:", data["snr_db"], "dB")
        st.write("Data type:", signal.dtype)
        st.write("Signal shape:", signal.shape)

else:
    st.info("Configure the signal parameters and press Generate IQ Signal.")
