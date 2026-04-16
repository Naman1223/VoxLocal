import pyaudio
import numpy as np
import torch
from silero_vad import load_silero_vad, VADIterator

# Import your model and transcription script to avoid reloading whisper
from .transcription import model as stt_model, transcription

class WakeWordDetector:
    def __init__(self, sample_rate=16000, chunk_size=512, wake_word="Junior"):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.wake_word = wake_word.lower()
        
        print("Loading Silero VAD model...")
        self.vad_model = load_silero_vad()
        self.vad_iterator = VADIterator(self.vad_model, sampling_rate=self.sample_rate)
        
        print("Loading Zozo (using shared Whisper model)...")
        self.stt_model = stt_model
        
        self.audio = pyaudio.PyAudio()
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        self.is_listening = False
        self.is_recording = False
        self.audio_buffer = []

    def on_wake_word_detected(self):
        """
        Trigger action when wake word is detected.
        """
        print(f"\n--- WAKE WORD DETECTED: {self.wake_word.upper()} ---")
        print("Junior is Live!")
        self.is_listening = False  # Stop the listen loop
        

    def process_speech(self, audio_bytes):
        """Transcribes a full block of recorded speech and checks for wake word."""
        # Convert raw bytes to float32 numpy array for whisper
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        segments, info = self.stt_model.transcribe(
            audio_float32,
            beam_size=5,
            vad_filter=True,
            initial_prompt="You are speaking in English",
            condition_on_previous_text=False
        )
        
        # Join segments to text
        text = " ".join([segment.text for segment in segments]).strip().lower()
        
        if text:
            print(f"Heard during wake word check: '{text}'")
            
        # Check if the wake word is mentioned inside the text
        if self.wake_word in text:
            self.on_wake_word_detected()

    def listen(self):
        self.is_listening = True
        print(f"Listening for wake word: '{self.wake_word}'...")
        try:
            while self.is_listening:
                audio_chunk = self.stream.read(self.chunk_size, exception_on_overflow=False)
                
                # Convert audio bytes to float32 tensor for Silero
                audio_int16 = np.frombuffer(audio_chunk, dtype=np.int16)
                audio_float32 = audio_int16.astype(np.float32) / 32768.0
                tensor_chunk = torch.from_numpy(audio_float32)
                
                # Check for speech using the iterator
                speech_dict = self.vad_iterator(tensor_chunk, return_seconds=True)
                
                if speech_dict:
                    if 'start' in speech_dict:
                        self.is_recording = True
                        self.audio_buffer = [audio_chunk]  # include the start chunk
                        
                    elif 'end' in speech_dict:
                        self.is_recording = False
                        # We have the full verbal phrase now. Let's transcribe it to check if it's the wake word
                        if self.audio_buffer:
                            complete_audio = b"".join(self.audio_buffer)
                            self.process_speech(complete_audio)
                            self.audio_buffer = []

                # Accumulate the buffer while speaking
                if self.is_recording:
                    self.audio_buffer.append(audio_chunk)
                    
        except KeyboardInterrupt:
            print("\nStopping VAD...")
        finally:
            self.stop()
            
    def stop(self):
        self.is_listening = False
        if hasattr(self, 'stream') and self.stream.is_active():
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, 'audio'):
            self.audio.terminate()

if __name__ == "__main__":
    # Updated to your new wake word
    detector = WakeWordDetector(wake_word="junior")
    detector.listen()
