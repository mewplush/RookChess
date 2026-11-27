import math
import random
from array import array

import pygame

RATE = 44100


def _render(parts):
    """parts: list of (start_ms, samples). Mixes them into one mono 16-bit Sound."""
    total = max(int(RATE * start / 1000) + len(s) for start, s in parts)
    mix = [0.0] * total
    for start, samples in parts:
        offset = int(RATE * start / 1000)
        for i, v in enumerate(samples):
            mix[offset + i] += v
    data = array("h", (int(max(-1.0, min(1.0, v)) * 32767) for v in mix))
    return pygame.mixer.Sound(buffer=data.tobytes())


def _tone(freq, ms, vol=0.5, decay=8.0, noise=0.0):
    n = int(RATE * ms / 1000)
    out = []
    for i in range(n):
        t = i / RATE
        env = math.exp(-decay * t / (ms / 1000)) * min(1.0, i / 80)  # quick attack
        v = math.sin(2 * math.pi * freq * t)
        if noise:
            v = v * (1 - noise) + random.uniform(-1, 1) * noise
        out.append(v * env * vol)
    return out


class Sounds:
    def __init__(self):
        self.enabled = True
        self.sounds = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(RATE, -16, 1, 512)
            self._build()
        except pygame.error:
            self.sounds = {}  # no audio device: stay silent

    def _build(self):
        thock = _tone(170, 90, 0.7, decay=9, noise=0.15)
        self.sounds = {
            "move": _render([(0, thock)]),
            "capture": _render([(0, _tone(120, 140, 0.8, decay=7, noise=0.55)),
                                (0, thock)]),
            "castle": _render([(0, thock), (110, thock)]),
            "check": _render([(0, thock), (70, _tone(880, 220, 0.35, decay=5))]),
            "promote": _render([(i * 70, _tone(f, 160, 0.4, decay=5))
                                for i, f in enumerate((523, 659, 784, 1047))]),
            "win": _render([(i * 140, _tone(f, 300, 0.45, decay=4))
                            for i, f in enumerate((523, 659, 784, 1047))]),
            "draw": _render([(0, _tone(440, 300, 0.4, decay=4)),
                             (200, _tone(440, 400, 0.4, decay=4))]),
        }

    def toggle(self):
        self.enabled = not self.enabled

    def play(self, name):
        sound = self.sounds.get(name)
        if self.enabled and sound:
            sound.play()