"""treffer.py – Selbstkontrolle Schlag für Schlag (29. Nov 2026, Inhaber: „für alle Male, für jeden Song“).

Jedes Element des neuen Schlagzeugs wird Schlag für Schlag mit seiner Original-Teilspur verglichen – für jeden Song gleich,
ohne Einstellungen je Song. Beide Seiten werden mit derselben Methode abgehört (Hülle im eigenen Frequenzband, Spitzen).

  getroffen  = Anteil der klaren Original-Schläge, zu denen das neue Schlagzeug innerhalb von 25 ms einen Schlag hat
  zusaetzlich = Anteil der neuen Schläge, an denen im Original kein Schlag zu hören ist
  daneben_ms = typischer Abstand (Median) der getroffenen Schläge
  stellen    = Zeitbereiche (Sekunden), in denen sich Fehler häufen – dort soll man hinhören
"""
import numpy as np

SR = 44100
BAND = dict(kick=(30, 150), snare=(1000, 5000), hihat=(5000, 15000), toms=(70, 400), becken=(3000, 14000))
ABSTAND_MS = dict(kick=90, snare=90, hihat=55, toms=70, becken=250)
KLAR_DB = dict(kick=-18, snare=-18, hihat=-22, toms=-16, becken=-14)


def _huelle(x, lo, hi):
    import scipy.signal as sg
    x = np.asarray(x, np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    x = sg.sosfiltfilt(sg.butter(4, [lo, min(hi, SR / 2 - 100)], 'band', fs=SR, output='sos'), x)
    h = int(.002 * SR)
    return np.convolve(np.abs(x), np.ones(h) / h, 'same')


def spitzen(x, teil, klar_db=None, ref=None):
    """Schläge einer Spur: Anschläge (Spektralfluss im eigenen Band, wie das Ohr einen neuen Schlag hört) und ihr Pegel
    (dB unter den lautesten Schlägen der Spur bzw. ref). Ausklang und Rauschen sind keine Anschläge."""
    import librosa
    lo, hi = BAND[teil]
    e = _huelle(x, lo, hi)
    import scipy.signal as sg
    xb = np.asarray(x, np.float64)
    if xb.ndim > 1:
        xb = xb.mean(1)
    xb = sg.sosfiltfilt(sg.butter(4, [lo, min(hi, SR / 2 - 100)], 'band', fs=SR, output='sos'), xb).astype(np.float32)
    on = librosa.onset.onset_detect(y=xb, sr=SR, hop_length=128, units='samples', backtrack=False,
                                    pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=0.05,
                                    wait=int(ABSTAND_MS[teil] / 1000 * SR / 128))
    w = int(.03 * SR)
    on = np.array([o for o in on if o + 1 < len(e)], int)
    if not len(on):
        return on, np.array([])
    p = on                                               # Zeit = Anschlag (Beginn), Pegel = Spitze danach
    lv = 20 * np.log10(np.array([e[o:o + w].max() for o in on]) + 1e-12)
    top = 20 * np.log10(ref) if ref is not None else float(np.percentile(lv, 95))
    lv = lv - top
    klar = KLAR_DB[teil] if klar_db is None else klar_db
    k = lv >= klar
    return p[k], lv[k]


def vergleich(neu, orig, teil, stoer=None, fenster_ms=25, neu_zeiten=None):
    """neu/orig: Spuren (Samples). stoer: Zeiten anderer Elemente (z. B. Kick/Snare beim Hi-Hat), an denen ein schwacher
    Original-Schlag nur Übersprechen ist."""
    n = min(len(neu), len(orig))
    po, lo_ = spitzen(orig[:n], teil)
    lo_, hi_ = BAND[teil]
    pn = np.sort(np.asarray(neu_zeiten, int)) if neu_zeiten is not None else spitzen(neu[:n], teil)[0]
    if stoer is not None and len(stoer) and len(po):
        st = np.sort(np.asarray(stoer))
        _, pegel = spitzen(orig[:n], teil)
        med = np.median(pegel) if len(pegel) else -99
        j = np.searchsorted(st, po); d = np.minimum(np.abs(po - st[np.clip(j - 1, 0, len(st) - 1)]),
                                                     np.abs(po - st[np.clip(j, 0, len(st) - 1)]))
        po = po[~((d < .03 * SR) & (pegel < med - 6))]
    if not len(po):
        return None
    w = int(fenster_ms / 1000 * SR)
    def naechster(a, b):
        if not len(b):
            return np.full(len(a), 10 ** 9)
        j = np.searchsorted(b, a); l_ = b[np.clip(j - 1, 0, len(b) - 1)]; r_ = b[np.clip(j, 0, len(b) - 1)]
        return np.where(np.abs(a - l_) < np.abs(a - r_), l_ - a, r_ - a)
    d_o = naechster(po, pn); hit = np.abs(d_o) <= w
    # zusätzliche neue Schläge: im Original nicht einmal ein leiser Schlag (−40 dB) in der Nähe
    po_leise, _ = spitzen(orig[:n], teil, klar_db=-40)
    d_n = naechster(pn, po_leise); extra = np.abs(d_n) > w
    fehl = np.r_[po[~hit], pn[extra]] / SR
    stellen = []
    if len(fehl):
        fehl.sort(); a = fehl[0]; z = 1; last = fehl[0]
        for t in fehl[1:]:
            if t - last <= 2.0:
                z += 1
            else:
                if z >= 3:
                    stellen.append([round(float(a), 1), round(float(last), 1), z])
                a, z = t, 1
            last = t
        if z >= 3:
            stellen.append([round(float(a), 1), round(float(last), 1), z])
    return dict(original=int(len(po)), neu=int(len(pn)), getroffen=round(float(hit.mean()), 3),
                zusaetzlich=round(float(extra.mean()) if len(pn) else 0.0, 3),
                daneben_ms=round(float(np.median(np.abs(d_o[hit])) / SR * 1000), 1) if hit.any() else None,
                stellen=sorted(stellen, key=lambda s: -s[2])[:8])
