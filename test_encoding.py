import numpy as np
from scipy.fft import ifft
import math

import matplotlib.pyplot as plt

from alamodem.FIRFilter import FIRFilter

GAIN = 10 # Adjust magnitude of transmitted data

def plot_mag_arg(complex_series: np.ndarray):
    assert len(complex_series.shape) == 1, "Complex series must be 1-D"
    x = range(complex_series.shape[0])
    _, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].bar(x, np.abs(complex_series))
    ax[1].bar(x, np.angle(complex_series))

    # Set ticks at multiples of pi/4 within the range of np.angle: [-pi, pi]
    ticks = np.arange(-4, 5) * np.pi / 4
    ax[1].set_yticks(ticks)
    ax[1].set_yticklabels([
        r"$\frac{" + ("" if n == 1 else "-" if n == -1 else str(n)) + r"\pi}{4}$" if n not in (0, 4, -4)
        else (r"$0$" if n == 0 else (r"$\pi$" if n == 4 else r"$-\pi$"))
        for n in range(-4, 5)
    ])

    plt.tight_layout()

byte_seq = b"HELLO WORLD"

# Map byte sequence to QPSK constellations, using Gray coding
n_dibits = len(byte_seq) * 4
n_ofdm = math.ceil(n_dibits / 511)
qpsk_len = 511 * (n_ofdm) # We zero-pad the data to be a multiple of 511 long
qpsk = np.zeros(qpsk_len, dtype=np.complex64)

inv_root_2 = 2 ** -0.5
constellations = GAIN * np.array([
    inv_root_2 + inv_root_2 * 1j,
    -inv_root_2 + inv_root_2 * 1j,
    -inv_root_2 - inv_root_2 * 1j,
    inv_root_2 - inv_root_2 * 1j
    ])

for byte_idx in range(len(byte_seq)):
    b = byte_seq[byte_idx]
    for dibit_idx in range(4):
        dibit = (0b11000000 & b) >> 6
        qpsk[byte_idx * 4 + dibit_idx] = constellations[dibit]
        b <<= 2


plot_mag_arg(qpsk)

# OFDM Modulator
# Map each 511-long chunk of qpsk onto an OFDM symbol

ofdm_symbols = np.zeros((n_ofdm, 1024), dtype=np.complex64)
for chunk_idx in range(n_ofdm):
    chunk = qpsk[chunk_idx * 511: chunk_idx * 511 + 512]
    ofdm_symbols[chunk_idx][1:512] = chunk
    ofdm_symbols[chunk_idx][513:] = np.conjugate(chunk)[::-1]

# Time-domain should take real values: floating point error has given these tiny imaginary parts.
time_symbols = np.real(np.apply_along_axis(ifft, 1, ofdm_symbols))
plot_mag_arg(time_symbols[0])

# Now we need to add the cyclic prefix
prefixed_symbols = np.apply_along_axis(lambda s: np.pad(s, (32, 0), mode="wrap"), 1, time_symbols)
transmitted_data = prefixed_symbols.flatten()

print("Transmitted data:", transmitted_data)

# Convolve with the channel's impulse response:
channel = FIRFilter("channel.csv")
output = np.convolve(transmitted_data, channel.pulse_response)

# Ignore noise for now, as noise added in weekend challenge is very low power.
print("Channel output:", output)
