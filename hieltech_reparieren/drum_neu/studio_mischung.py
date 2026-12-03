# -*- coding: utf-8 -*-
"""studio_mischung.py – feste Studio-Mischung der Schlagzeug-Elemente (2. Dez 2026, Inhaber).
Die Lautstärke jedes Elements richtet sich NICHT nach der getrennten KI-Spur (die ist schwach, ohne Dynamik, voller
Artefakte), sondern nach einer festen Mischung wie bei einer Studio-Aufnahme. Gemessen wird je Element die Lautheit
der Hauptschläge (K-Filter wie LUFS, 50-ms-Fenster am Anschlag, 80. Perzentil = die normalen kräftigen Schläge,
leise Vorschläge/Ghost-Notes zählen nicht). Jedes Element bekommt einen festen Faktor – die Dynamik Schlag für Schlag
(Akzente, Vorschläge, Fills) bleibt dabei genau erhalten. Feinabstimmung macht der Nutzer danach im eigenen Programm.
Gilt für jeden Song gleich, Mac und RunPod (nur numpy/scipy)."""
import numpy as np
import scipy.signal as sg

# Soll-Lautheit der Hauptschläge in dB, bezogen auf die Kick (= 0). Einstellbar über studio_mischung.json.
SOLL_DB = {
    "kick": 0.0,
    "snare": -1.0,        # normale Snare
    "snare_hoch": -3.0,   # hohe Snare / Timbale (Fills, Akzente)
    "rim": -4.0,          # Cross-Stick/Rim klingt kürzer, wirkt bei gleicher Spitze lauter
    "toms": -2.0,
    "hihat": -11.0,       # Hi-Hat deutlich hinter Kick und Snare
    "becken": -7.0,       # Crash/China/Splash: Anschlag; der lange Ausklang trägt von selbst
}
SR = 44100


def _k_filter(x, sr):
    import lautheit_bs1770 as lb
    m = lb.Meter(sr)
    for b, a in m.filter:
        x = sg.lfilter(b, a, x, axis=0)
    return x


def schlag_lautheit(x, sr=SR):
    """Lautheit der Hauptschläge eines Elements in dB (None, wenn das Element stumm ist)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(1)
    if not np.any(np.abs(x) > 1e-5):
        return None
    k = _k_filter(x, sr)
    w = int(0.05 * sr)
    e = np.sqrt(np.convolve(k ** 2, np.ones(w) / w, mode="same")) + 1e-12   # 50-ms-Lautheit
    ed = 20 * np.log10(e)
    # Anschläge: Spitzen der 50-ms-Lautheit, mindestens 60 ms auseinander, höchstens 40 dB unter der lautesten
    pk, _ = sg.find_peaks(ed, distance=int(0.06 * sr), height=ed.max() - 40, prominence=3)
    if len(pk) == 0:
        return float(ed.max())
    return float(np.percentile(ed[pk], 80))


def mischen(spuren, gruppe_von, soll=None, sr=SR):
    """spuren: {name: array}; gruppe_von: {name: 'kick'|'snare'|...}. Alle Spuren einer Gruppe bekommen denselben
    Faktor (gemessen an der Summe der Gruppe). Gibt {name: faktor_db} und {gruppe: (ist_db, soll_db)} zurück."""
    soll = dict(SOLL_DB, **(soll or {}))
    grp = {}
    for n, g in gruppe_von.items():
        if n in spuren:
            grp.setdefault(g, []).append(n)
    ist = {}
    for g, ns in grp.items():
        ist[g] = schlag_lautheit(sum(np.asarray(spuren[n], dtype=np.float64) for n in ns), sr)
    if ist.get("kick") is None:                        # ohne Kick: auf die lauteste Gruppe beziehen
        bezug = max((v for v in ist.values() if v is not None), default=0.0)
        bezug_soll = max((soll.get(g, -6.0) for g, v in ist.items() if v is not None), default=0.0)   # 3. Dez: alles still
    else:
        bezug, bezug_soll = ist["kick"], soll["kick"]
    faktor, info = {}, {}
    for g, ns in grp.items():
        if ist[g] is None:
            continue
        ziel = bezug + (soll.get(g, -6.0) - bezug_soll)
        d = float(np.clip(ziel - ist[g], -30, 30))
        info[g] = {"vorher_db_zur_kick": round(ist[g] - bezug, 1), "soll_db_zur_kick": round(soll.get(g, -6.0) - bezug_soll, 1),
                   "geaendert_db": round(d, 1)}
        for n in ns:
            faktor[n] = d
    return faktor, info


def lautmachen_und_pruefen(spuren, gruppe_von, ziel_lufs, soll=None, sr=SR, toleranz_db=1.0, runden=4):
    """Ganzes Schlagzeug auf ziel_lufs (lieber laut), Spitzen über 0,98 sanft begrenzt – danach KONTROLLE: jedes
    Element wird im fertigen Ergebnis noch einmal gemessen; weicht eins mehr als toleranz_db vom Soll ab, wird es
    nachgeregelt und neu geprüft. Gibt (mix, spuren_fertig, bericht) zurück; alle Spuren zusammen = mix."""
    import lautheit_bs1770 as lb
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    m = lb.Meter(sr)
    sp = {n: np.asarray(v, dtype=np.float64) for n, v in spuren.items()}
    fak, info0 = mischen(sp, gruppe_von, soll, sr)
    for n, d in fak.items():
        sp[n] = sp[n] * 10 ** (d / 20)
    # „lieber laut“, aber sauber: höchstens 3 dB Begrenzung an den lautesten Spitzen (sonst pumpt die Kick)
    _roh = sum(sp.values()); _lp = m.integrated_loudness(_roh * 0.98 / (np.abs(_roh).max() + 1e-12))
    ziel_lufs = float(min(ziel_lufs, _lp + 3.0))
    pruef = []
    for runde in range(runden):
        roh = sum(sp.values())
        g = 10 ** ((ziel_lufs - m.integrated_loudness(roh)) / 20)
        for _ in range(10):                            # Begrenzer nimmt Spitzen → nachregeln, bis die Lautheit stimmt
            mix = roh * g
            gr = np.minimum(1, 0.98 / (np.abs(mix).max(1) + 1e-9))
            gr = uniform_filter1d(minimum_filter1d(gr, 441), 441)
            mix = np.clip(mix * gr[:, None], -.99, .99)
            d_ = ziel_lufs - m.integrated_loudness(mix)
            if abs(d_) < .3:
                break
            g *= 10 ** (d_ / 20)
        fertig = {n: np.clip(v * g * gr[:, None], -.99, .99) for n, v in sp.items()}
        # Kontrolle: im fertigen Ergebnis nachmessen
        _, info = mischen(fertig, gruppe_von, soll, sr)
        abw = {k: v["geaendert_db"] for k, v in info.items()}
        pruef.append({"runde": runde + 1, "abweichung_db": abw,
                      "lufs": round(m.integrated_loudness(mix), 1), "begrenzt_db": round(float(20 * np.log10(gr.min())), 1)})
        schlecht = {k: v for k, v in abw.items() if abs(v) > toleranz_db}
        if not schlecht:
            break
        for n, grp in gruppe_von.items():
            if grp in schlecht and n in sp:
                sp[n] = sp[n] * 10 ** (schlecht[grp] / 20)
    ok = all(abs(v) <= toleranz_db for v in pruef[-1]["abweichung_db"].values())
    return mix, fertig, {"mischung": info0, "kontrolle": pruef, "kontrolle_ok": ok, "ziel_lufs": ziel_lufs}


def aufnahme(spuren, gruppe_von, soll=None, sr=SR, spitze_dbfs=-3.0, toleranz_db=1.0):
    """2. Dez 2026 (Inhaber): Ergebnis wie eine professionelle Studio-Aufnahme akustischer Drums, fertig zum Mischen
    und Mastern – feste Lautstärken der Elemente zueinander (studio_mischung), KEIN Begrenzer, KEIN Mastering,
    unabhängig von der Lautheit des Songs. Das ganze Schlagzeug wird nur als Ganzes so gestellt, dass die lauteste
    Spitze bei spitze_dbfs liegt (Reserve zum Mischen). Danach KONTROLLE: jedes Element im fertigen Ergebnis
    nachmessen; Abweichung > toleranz_db → nachregeln und neu prüfen. Alle Spuren zusammen = ganzes Schlagzeug."""
    import lautheit_bs1770 as lb
    m = lb.Meter(sr)
    sp = {n: np.asarray(v, dtype=np.float64) for n, v in spuren.items()}
    fak, info0 = mischen(sp, gruppe_von, soll, sr)
    for n, d in fak.items():
        sp[n] = sp[n] * 10 ** (d / 20)
    pruef = []
    for runde in range(4):
        mix = sum(sp.values())
        _sp = float(np.abs(mix).max()) if np.size(mix) else 0.0
        g = 10 ** (spitze_dbfs / 20) / _sp if _sp > 1e-9 else 1.0   # 3. Dez: stiller/leerer Song → unverändert
        fertig = {n: v * g for n, v in sp.items()}; mix = mix * g
        _, info = mischen(fertig, gruppe_von, soll, sr)           # Kontrolle im fertigen Ergebnis
        abw = {k: v["geaendert_db"] for k, v in info.items()}
        _l = m.integrated_loudness(mix) if np.size(mix) else float("-inf")
        pruef.append({"runde": runde + 1, "abweichung_db": abw, "lufs": round(_l, 1) if np.isfinite(_l) else None,
                      "spitze_dbfs": round(float(20 * np.log10((np.abs(mix).max() if np.size(mix) else 0) + 1e-12)), 1)})
        schlecht = {k: v for k, v in abw.items() if abs(v) > toleranz_db}
        if not schlecht:
            break
        for n, grp in gruppe_von.items():
            if grp in schlecht and n in sp:
                sp[n] = sp[n] * 10 ** (schlecht[grp] / 20)
    ok = all(abs(v) <= toleranz_db for v in pruef[-1]["abweichung_db"].values())
    return mix, fertig, {"mischung": info0, "kontrolle": pruef, "kontrolle_ok": ok, "art": "Studio-Aufnahme ohne Begrenzer"}
