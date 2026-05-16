from pathlib import Path

from alamodem.FIRFilter import FIRFilter
from alamodem.Receiver import Receiver

channel = FIRFilter(Path("channel.csv"))

receiver = Receiver(channel)

receiver.recover_wav(Path("data/file01.wav"))
