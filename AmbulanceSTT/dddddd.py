import ctranslate2
print("ctranslate2:", ctranslate2.__version__)
print("CUDA devices:", ctranslate2.get_cuda_device_count())
print("Supported compute types:", ctranslate2.get_supported_compute_types("cuda"))

from faster_whisper import WhisperModel
print("Loading model...")
model = WhisperModel("small.en", device="cuda", compute_type="float16")
print("Loaded!")

segments, info = model.transcribe("recording.wav")
print("Transcribing...")
print(" ".join(s.text for s in segments))