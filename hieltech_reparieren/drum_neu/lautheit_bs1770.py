# -*- coding: utf-8 -*-
"""lautheit_bs1770.py – Lautheit (LUFS) nach ITU-R BS.1770-4, ohne Zusatz-Modul (2. Dez 2026).
Ersetzt pyloudnorm (fehlte in der App-Umgebung → KI-Plan stürzte ab). Gleiche Rechnung wie pyloudnorm:
K-Filter (Hochregal + Hochpass), Blöcke 400 ms mit 75 % Überlappung, Tor −70 LUFS absolut und −10 LU relativ.
Läuft mit numpy + scipy – auf dem Mac und auf RunPod gleich."""
import numpy as np
import scipy.signal as sg


def _biquad(G, Q, fc, rate, art):
    A = 10 ** (G / 40.0); w0 = 2 * np.pi * fc / rate; al = np.sin(w0) / (2 * Q); c = np.cos(w0)
    if art == "high_shelf":
        b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al)]
        a = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
             (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al]
    else:  # high_pass
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + al, -2 * c, 1 - al]
    return np.array(b) / a[0], np.array(a) / a[0]


class Meter:
    def __init__(self, rate, block_size=0.400):
        self.rate = rate; self.block_size = block_size
        self.filter = [_biquad(4.0, 1 / np.sqrt(2), 1500.0, rate, "high_shelf"),
                       _biquad(0.0, 0.5, 38.0, rate, "high_pass")]

    def integrated_loudness(self, data):
        x = np.asarray(data, dtype=np.float64)
        if x.size == 0:
            return float("-inf")
        if x.ndim == 1:
            x = x[:, None]
        x = x[:, :5]
        for b, a in self.filter:
            x = sg.lfilter(b, a, x, axis=0)
        n = int(round(self.block_size * self.rate)); step = int(round(n * 0.25))
        if len(x) < n:
            return float("-inf")
        anz = (len(x) - n) // step + 1
        z = np.array([np.mean(x[j * step:j * step + n] ** 2, axis=0) for j in range(anz)])   # [Blöcke, Kanäle]
        G = np.array([1.0, 1.0, 1.0, 1.41, 1.41])[:x.shape[1]]
        l = -0.691 + 10 * np.log10(np.maximum((G * z).sum(1), 1e-20))
        ok = l >= -70.0
        if not ok.any():
            return float("-inf")
        rel = -0.691 + 10 * np.log10((G * z[ok].mean(0)).sum()) - 10.0
        ok2 = ok & (l > rel)
        if not ok2.any():
            return float("-inf")
        return float(-0.691 + 10 * np.log10((G * z[ok2].mean(0)).sum()))
