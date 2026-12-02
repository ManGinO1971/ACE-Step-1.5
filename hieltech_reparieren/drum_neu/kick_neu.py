# -*- coding: utf-8 -*-
"""kick_neu.py – Kick wie ein echter Reggae-Schlagzeuger (3. Dez 2026, Inhaber).
• EINE Kick im ganzen Song: Kick_tief_rund_220ms_AI_3001-1 (tief, richtige Reggae-Kick).
• Mehrere Schläge kurz hintereinander (Abstand ≤ 0,6 Viertel, z. B. Sechzehntel/Achtel): der erste mit 3001-1, die
  folgenden mit Kick_tief_dunkel_215ms_AI_3001-2 (wie ein echter Fuß, der zweite Schlag klingt etwas dunkler).
• Schläge: KI (ADTOF) hört, wo die Kick spielt; der genaue Anschlag kommt aus dem Tiefbass (< 150 Hz) des ganzen
  Schlagzeugs (nicht aus der getrennten Spur – die ist bei KI-Songs schwach und voller Reste).
• Gefühl: Lautstärke je Schlag folgt dem Original maßvoll (50 % der Abweichung, höchstens ±3 dB); der Klang selbst
  bleibt unverändert (kein EQ an die KI-Spur). Ein Schlag klingt bis zum nächsten Kick-Schlag (der Fuß stoppt das Fell).
Gilt für jeden Song gleich, Mac und RunPod (numpy/scipy/soundfile)."""
import numpy as np
import scipy.signal as sg
import soundfile as sf

SR = 44100
HAUPT = "Kick_tief_rund_220ms_AI_3001-1.wav"
FOLGE = "Kick_tief_dunkel_215ms_AI_3001-2.wav"


def _klang(pfad):
    x, sr = sf.read(pfad, always_2d=True)
    if sr != SR:
        x = sg.resample_poly(x, SR, sr, axis=0)
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    m = np.abs(x.mean(1)); st = max(0, int(np.argmax(m > m.max() * 0.1)) - 44)
    x = x[st:]
    return x / (np.abs(x).max() + 1e-12), 44                         # Anschlag liegt 1 ms nach Dateianfang


def anschlaege(drums_mono, ki_kick_s):
    """Genauer Anschlag je KI-Kick: Anstieg des Tiefbasses (< 150 Hz) im ganzen Schlagzeug, ±40 ms um die KI-Stelle."""
    b, a = sg.butter(4, 150 / (SR / 2), "low")
    t = sg.filtfilt(b, a, drums_mono)
    env = np.abs(sg.hilbert(t))
    out = []
    for s in sorted(ki_kick_s):
        p = int(s * SR); lo, hi = max(0, p - int(.04 * SR)), min(len(env), p + int(.04 * SR))
        if hi - lo < 10:
            continue
        w = env[lo:hi]; pk = lo + int(np.argmax(w))
        an = lo + int(np.argmax(env[lo:pk + 1] >= 0.5 * env[pk])) if pk > lo else pk   # 50 % der Hülle = Anschlag
        if out and an - out[-1][0] < int(.03 * SR):
            continue
        out.append((an, 20 * np.log10(env[pk] + 1e-12)))
    return out


def spur(drums_mono, ki_kick_s, viertel_s, kit_dir, n=None):
    """Kick-Spur (Stereo) + gespielte Schläge [(einsatz, gain_db, klang)] + Bericht."""
    import os
    n = n or len(drums_mono)
    H = anschlaege(drums_mono, ki_kick_s)
    k1, v1 = _klang(os.path.join(kit_dir, HAUPT)); k2, v2 = _klang(os.path.join(kit_dir, FOLGE))
    med = float(np.median([l for _, l in H])) if H else 0.0
    y = np.zeros((n, 2)); gesp = []; folge = 0
    for j, (an, lv) in enumerate(H):
        kurz = j > 0 and (an - H[j - 1][0]) <= 0.6 * viertel_s * SR
        x, vor = (k2, v2) if kurz else (k1, v1); folge += kurz
        g = float(np.clip(0.5 * (lv - med), -3, 3))
        x = x * 10 ** (g / 20); st = an - vor
        L = min(len(x), n - st)
        if j + 1 < len(H):
            L = min(L, max(int(.03 * SR), H[j + 1][0] - st))          # nächster Schlag stoppt das Fell
            f = min(int(.01 * SR), L // 3); x = x[:L].copy(); x[L - f:L] *= np.linspace(1, 0, f)[:, None]
        if st >= 0 and L > 0:
            y[st:st + L] += x[:L]
        gesp.append((int(an), g, FOLGE if kurz else HAUPT))
    # Selbstprüfung Timing: Tiefbass neu gegen Original je Schlag vergleichen (Kreuzkorrelation), typischen Versatz
    # (Median, 1–25 ms) für die ganze Spur ausgleichen – kommt vom Klang-Anfang, nicht vom Schlagzeuger
    bl, al = sg.butter(4, 150 / (SR / 2), "low")
    lo_o = sg.filtfilt(bl, al, drums_mono[:n]); lo_n = sg.filtfilt(bl, al, y.mean(1))
    lags = []
    for an, _, _ in gesp:
        A = lo_o[an - int(.05 * SR):an + int(.1 * SR)]; B = lo_n[an - int(.05 * SR):an + int(.1 * SR)]
        if an > int(.05 * SR) and len(A) == len(B) == int(.15 * SR):
            c = sg.correlate(A, B, "full"); lags.append(int(np.argmax(c)) - (len(B) - 1))
    vers = int(np.median(lags)) if lags else 0
    if int(.001 * SR) <= abs(vers) <= int(.025 * SR):
        y = np.roll(y, vers, axis=0)
        if vers < 0:
            y[vers:] = 0
        else:
            y[:vers] = 0
        gesp = [(a_ + vers, g_, k_) for a_, g_, k_ in gesp]
    else:
        vers = 0
    return y, gesp, {"schlaege": len(H), "timing_ausgleich_ms": round(vers / SR * 1000, 1), "folgeschlaege_3001_2": int(folge), "klang": HAUPT,
                     "dynamik_db": [round(min(g for _, g, _ in gesp), 1), round(max(g for _, g, _ in gesp), 1)] if gesp else None}
