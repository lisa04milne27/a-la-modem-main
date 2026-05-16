from pathlib import Path
import csv
import numpy as np
from scipy.fft import fft, ifft

class FIRFilter:
    def __init__(self, csv_file: str | Path):
        with open(csv_file, "r") as f:
            reader = csv.reader(f)
            self.pulse_response = np.array([float(line[0]) for line in reader])
            self.response_length = self.pulse_response.shape[0]
            self.dft = np.array(fft(self.pulse_response))
    
    def n_dft(self, n: int) -> np.ndarray:
        pad_length = n - self.response_length
        assert pad_length >= 0, "n must be geq the pulse response length of the filter"
        if pad_length == 0:
            return self.dft
        
        padded_response = np.pad(self.pulse_response, (0, pad_length), constant_values=0)
        return np.array(fft(padded_response))
    
    def recover_pre_channel(self, signal: np.ndarray) -> np.ndarray:
        # The channel has (linearly) convolved the signal with the channel's impulse response
        # This is equivalent to pointwise multiplication of the Fourier transform of the two
        # Hence, we can undo it by dividing through by the response's Fourier transform

        # Discard the padded bits
        size = signal.shape[0]
        FIR_size = self.dft.shape[0]
        n_symbols = size // FIR_size
        padding = size - FIR_size * (n_symbols)
        signal = signal[:-padding]

        signal_dft = np.array(fft(signal))
        # TODO This doesn't work yet at all! Need to calculate DFT of padded response
        raise NotImplementedError("This doesn't work yet!")