from pathlib import Path
from scipy.io import wavfile

from .FIRFilter import FIRFilter

class Receiver:
    def __init__(self, channel: FIRFilter):
        self.channel = channel
    
    def recover_wav(self, wav_path: Path):
        rate, rec_data = wavfile.read(wav_path)  
        print("Received data:", rec_data) 
        sent_data = self.channel.recover_pre_channel(rec_data)
        print("Pre-channel data:", sent_data)
