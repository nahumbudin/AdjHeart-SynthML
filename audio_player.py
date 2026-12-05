from pathlib import Path
from tkinter import messagebox
import pygame

class AudioPlayer:
    def __init__(self):
        pygame.mixer.init()

    def play(self, path: Path, on_status=None):
        if not path.is_file():
            messagebox.showerror("Audio Error", f"File not found:\n{path}")
            return
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()
            if on_status:
                on_status(f"Playing: {path.name}")
        except Exception as e:
            messagebox.showerror("Playback Error", f"Could not play audio:\n{e}")

    def stop(self, on_status=None):
        pygame.mixer.music.stop()
        if on_status:
            on_status("Playback stopped.")
