#!/usr/bin/env python3
"""
HELTECH Stems – Schlagzeug neu einspielen (Stand 4. Nov 2026, getestet mit „Rise Up Jah Children“ v9).

Eingabe: eine Schlagzeug-Spur (am besten sauber getrennt). Ablauf:
  1. Trennung in Kick / Snare / Toms / Hi-Hat / Ride / Crash (MDX23C-DrumSep über audio-separator)
  2. Schlag-Karte je Teil (Zeit + Lautstärke jedes Schlags)
  3. Neu spielen mit dem Reggae-Kit aus den eigenen Loops (Kick, Snare, Rimshot, Hi-Hat),
     Toms aus Muldjord/Shots (immer voll ausklingend), Becken Muldjord Crash L/R
     - jeder Schlag am Anschlag ausgerichtet, Lautstärke = Spitze im Original
     - je Song nur die ähnlichsten Kit-Varianten, Ausklang (Kick/Snare/HH) an das Original angeglichen
     - Hi-Hat: Becken-Übersprechen raus, Trennverlust ausgeglichen, gleichmäßige Grundlautstärke
     - Becken: Einsatz/Lautstärke aus der Becken-Spur, Variante nach Ausklang-Verlauf
  4. Ausgabe: drums_neu.wav + Einzelteile + bericht.json

Aufruf:
  python drums_neu_step.py <schlagzeug.wav> <ausgabe_ordner>
        [--hh-ref VON,BIS]          Hi-Hat-Bezugsstelle in Sekunden (sonst automatisch)
        [--fremd-trommel]           gestimmte Fremd-Trommel aus der Snare-Spur entfernen
        [--teile-ordner ORDNER]     schon getrennte Teile benutzen (überspringt Schritt 1)
        [--weg-json DATEI]          Zeiten (s) je Teil, die nicht nachgespielt werden
        [--rimshot-note 37|40]      MIDI-Note für Rimshot (37 Side Stick = Standard, 40 echter Rimshot)
        [--timing-korrigieren]      Timing-Wackeln entfernen (Kick/Snare, Gefühl des Songs bleibt)
        [--midi-bpm 120]            Tempo der MIDI-Datei (Standard 120 wie ein neues Logic-Projekt)
        [--modelle ORDNER]          Modell-Ordner für audio-separator
        [--s53-toms/--s53-snare/--s53-congas/--s53-percussion/--s53-hh DATEI]
                                    18. Nov 2026: 53er-Spuren des ganzen Songs – Trommeln werden damit aus Toms und
                                    Snare abgezogen, bevor gespielt wird (siehe trommeln_abziehen); die Haupt-Snare
                                    des Songs bleibt dabei geschützt (snare_schutz.py)
  19. Nov 2026 (Hörtests Rise Up + 4 Songs): beim ganzen Schlagzeug danach der Feinschliff (drum_feinschliff.py):
        Hi-Hat-Muster des Songs gleich laut, eine Snare + hohe Snare/Fills, ein Kick-Klang, Toms und Becken in der
        richtigen Lautstärke. Ohne 53er-Spuren (Eingabe = Drum-Spur) läuft nur, was ohne sie geht.
Ausgabe auf stdout (letzte Zeile): JSON {"ok": true, "datei": ..., ...}
"""
import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import drum_ersatz as d  # noqa: E402
import kit_render as kr  # noqa: E402

SR = d.SR
TEILE = ("kick", "snare", "hihat", "toms", "becken")


def melde(text):
    print(text, flush=True)

def _gpu():
    """GPU-Schalter der App (gpu_rechner.py): Modul zurück, wenn „GPU“ gewählt ist, sonst None."""
    try:
        sys.path.insert(0, os.path.expanduser("~/HELTECH_Stems"))
        import gpu_rechner as G
        return G if G.gpu_an() else None
    except Exception:  # noqa: BLE001
        return None


def _speicher():
    """Speicher der App für schon gerechnete Trennungen (gpu_rechner.py) – unabhängig vom Schalter GPU/CPU."""
    try:
        sys.path.insert(0, os.path.expanduser("~/HELTECH_Stems"))
        import gpu_rechner as G
        return G
    except Exception:  # noqa: BLE001
        return None


try:
    sys.path.insert(0, os.path.expanduser("~/HELTECH_Stems"))
    from merker import merke
except Exception:  # noqa: BLE001 – ohne Merker läuft alles wie bisher
    def merke(*_a, **_k):
        return lambda fn: fn



# ---------------------------------------------------------------- 1. Trennung
def alle_spuren_sichern(sep_obj, eingabe, roh, dateien):
    """Manche Fassungen von audio-separator speichern bei Modellen mit mehr als zwei Spuren (z. B. DrumSep: Kick, Snare,
    Toms, Hi-Hat, Ride, Crash) nur die ersten zwei. Das Modell liefert intern aber alle – dann werden sie hier direkt
    abgeholt und gespeichert (auf RunPod so erprobt in stems_drums_step.py). Rückgabe: Liste aller Dateien."""
    import numpy as np
    import soundfile as sf
    try:
        mi = sep_obj.model_instance
        cfg = getattr(mi, "model_data_cfgdict", None)
        namen = [str(n) for n in cfg.training.instruments]
    except Exception:  # noqa: BLE001 – Modell ohne Spuren-Liste (z. B. VR-/Demucs-Modelle): nichts zu tun
        return dateien
    da = " ".join(os.path.basename(f).lower() for f in dateien)
    if len(namen) <= 2 or all(f"({n.lower()})" in da for n in namen):
        return dateien
    mi.audio_file_path = eingabe
    mi.audio_file_base = os.path.splitext(os.path.basename(eingabe))[0]
    quellen = mi.demix(mix=mi.prepare_mix(eingabe))
    if not isinstance(quellen, dict):
        return dateien
    sr = int(getattr(mi, "sample_rate", 44100) or 44100)
    neu = []
    for n in namen:
        if n not in quellen:
            continue
        y = np.asarray(quellen[n], dtype=np.float32)
        y = y.T if y.ndim == 2 and y.shape[0] == 2 else y
        spitze = float(np.max(np.abs(y))) if y.size else 0.0
        if spitze > 0.9:                                   # wie audio-separator: nur zu laute Spuren absenken
            y = y * (0.9 / spitze)
        p = os.path.join(roh, f"{mi.audio_file_base}_({n})_direkt.wav")
        sf.write(p, y, sr, subtype="PCM_24")
        neu.append(p)
    return neu or dateien


def trennen(eingabe, ziel, modelle):
    roh = os.path.join(ziel, "teile_roh")
    os.makedirs(roh, exist_ok=True)
    dateien = None
    G = _gpu()
    if G:
        try:
            sp = G.trenne(eingabe, {"art": "sep", "modell": "MDX23C-DrumSep-aufr33-jarredou.ckpt"},
                          "trennt das Schlagzeug", pflicht=("kick", "snare", "hh", "toms"))
            dateien = list(sp.values())
        except Exception as e:  # noqa: BLE001
            melde(f"… GPU nicht verfügbar ({str(e)[:150]}) – rechne auf dem Mac")
    Sp = _speicher()
    if dateien is None and Sp:
        da = Sp.gespeichert(eingabe, Sp.A_SCHLAGZEUG)
        if da and all(t in da for t in ("kick", "snare", "hh", "toms")):
            melde("… Schlagzeug-Trennung schon vorhanden (Zwischenspeicher) – wird wiederverwendet")
            dateien = list(da.values())
    if dateien is None:                            # 21. Nov 2026: auf RunPod die Trennung wie auf dem Mac (audio-separator 0.44.5)
        try:
            sys.path.insert(0, os.path.dirname(os.path.dirname(HIER)))
            import hieltech_sep_aufruf
            dateien = hieltech_sep_aufruf.trennen(eingabe, "MDX23C-DrumSep-aufr33-jarredou.ckpt", roh, modelle)
        except Exception:  # noqa: BLE001 – auf dem Mac gibt es das nicht: wie bisher
            dateien = None
    if dateien is None:
        import torch
        torch.backends.mps.is_available = lambda: False          # wie im App-Server: MPS macht hier Probleme
        from audio_separator.separator import Separator
        sep = Separator(output_dir=roh, model_file_dir=modelle, output_format="WAV")
        sep.load_model("MDX23C-DrumSep-aufr33-jarredou.ckpt")
        dateien = [f if os.path.isabs(f) else os.path.join(roh, f) for f in sep.separate(eingabe)]
        dateien = alle_spuren_sichern(sep, eingabe, roh, dateien)
        if Sp:
            import re as _re
            nach_tag = {}
            for f in dateien:
                tags = _re.findall(r"\(([^)]+)\)", os.path.basename(f))
                if tags:
                    nach_tag[_re.sub(r"[^a-z0-9]+", "_", tags[-1].lower()).strip("_")] = f
            if all(t in nach_tag for t in ("kick", "snare", "hh", "toms")):
                dateien = list(Sp.merken(eingabe, Sp.A_SCHLAGZEUG, nach_tag).values())
    def hol(tag):
        f = [p for p in dateien if f"({tag})" in os.path.basename(p) or os.path.basename(p).lower() == f"{tag}.wav"]
        return sf.read(f[0], always_2d=True)[0] if f else None
    teile_dir = os.path.join(ziel, "teile")
    os.makedirs(teile_dir, exist_ok=True)
    for neu, tags in {"kick": ["kick"], "snare": ["snare"], "hihat": ["hh"], "toms": ["toms"],
                      "becken": ["ride", "crash"]}.items():
        xs = [hol(t) for t in tags]
        xs = [x for x in xs if x is not None]
        if not xs:
            raise RuntimeError(f"Trennung lieferte kein '{neu}'")
        n = min(len(x) for x in xs)
        sf.write(os.path.join(teile_dir, neu + ".flac"), sum(x[:n] for x in xs), SR, subtype="PCM_24")
    for tag in ("ride", "crash"):                  # einzeln nur fürs MIDI (Ride 51 / Crash 49, 57)
        x = hol(tag)
        if x is not None:
            sf.write(os.path.join(teile_dir, tag + ".flac"), x, SR, subtype="PCM_24")
    import shutil
    shutil.rmtree(roh, ignore_errors=True)          # große Zwischen-WAVs der Trennung nicht aufheben
    return teile_dir


# ---------------------------------------------- 18. Nov 2026: Trommeln abziehen (53er-Modell entscheidet)
def _stereo_lesen(pfad, n=None):
    x, s = sf.read(pfad, always_2d=True)
    if s != SR:
        import librosa
        x = librosa.resample(x.T.astype(np.float32), orig_sr=s, target_sr=SR).T
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    x = x[:, :2].astype(np.float32)
    if n is not None:
        x = x[:n] if len(x) >= n else np.pad(x, ((0, n - len(x)), (0, 0)))
    return x


def trommeln_abziehen(teile_dir, ziel, s53, bericht):
    """Die Schlagzeug-Teilung (DrumSep) kennt nur Schlagzeug: Djembe, Conga, Bongo … landen bei Toms oder Snare und
    werden dann als Tom nachgespielt. Das 53er-Modell kennt Toms und Snare UND Congas/Percussion als eigene
    Instrumente. Darum wird hier jeder Klanganteil (Zeit × Frequenz) der Toms- und der Snare-Spur dem Instrument
    zugeordnet, dem er laut 53er gehört (Wiener-Verteilung wie bei der 53er-Fassung 2):
        Anteil fürs Schlagzeug = |Tom/Snare (53er)|² / (|Tom/Snare (53er)|² + |Congas + Percussion (53er)|²)
    Wo beide 53er-Spuren still sind, bleibt die Schlagzeug-Spur unverändert (kein Ratespiel). Kick, Hi-Hat und Becken
    bleiben unberührt. Ergebnis: neuer Teile-Ordner „teile_ohne_trommeln“ (Original-Teile bleiben erhalten)."""
    import shutil
    from scipy.ndimage import uniform_filter
    from scipy.signal import stft, istft
    trommel = [p for p in (s53.get("congas"), s53.get("percussion")) if p and os.path.exists(p)]
    if not trommel:
        return teile_dir
    neu_dir = os.path.join(ziel, "teile_ohne_trommeln")
    os.makedirs(neu_dir, exist_ok=True)
    for f in os.listdir(teile_dir):
        if f.endswith(".flac"):
            shutil.copy2(os.path.join(teile_dir, f), os.path.join(neu_dir, f))
    info = {"trommel_spuren": [os.path.basename(p) for p in trommel]}
    N, H = 2048, 512
    for teil in ("toms", "snare"):
        bez = s53.get(teil)
        pfad = os.path.join(teile_dir, teil + ".flac")
        if not (bez and os.path.exists(bez) and os.path.exists(pfad)):
            info[teil] = "keine 53er-Spur – unverändert"
            continue
        x = _stereo_lesen(pfad)
        n = len(x)
        tr = sum(_stereo_lesen(p, n) for p in trommel).mean(1)
        tr_cg = tr
        if teil == "snare" and s53.get("congas") and os.path.exists(s53["congas"]):
            # 26. Nov 2026 (Prüf-Sammlung Money + Stand The Ghetto): die 53er-„Percussion“ enthält oft den Rim/die Snare
            # selbst (Money: −11 dB an jedem Kick-Schlag) – beim Aussortieren einzelner Schläge zählen nur die Congas
            tr_cg = _stereo_lesen(s53["congas"], n).mean(1)
        b = _stereo_lesen(bez, n).mean(1)
        _, _, B = stft(b, SR, nperseg=N, noverlap=N - H)
        _, _, T = stft(tr, SR, nperseg=N, noverlap=N - H)
        pb, pt = np.abs(B) ** 2, np.abs(T) ** 2
        eps = 1e-3 * float(np.mean(pb + pt)) + 1e-12      # wo beide 53er-Spuren still sind: Maske ≈ 1
        m = (pb + eps) / (pb + pt + eps)
        m = np.clip(uniform_filter(m, size=(3, 3)), 0.02, 1.0)
        aus = np.zeros_like(x)
        for k in range(2):
            _, _, X = stft(x[:, k], SR, nperseg=N, noverlap=N - H)
            _, y = istft(X * m[:, :X.shape[1]], SR, nperseg=N, noverlap=N - H)
            aus[:, k] = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
        # Schritt 2 (18. Nov, Hörtest: Trommeln nur leiser, nicht weg): jeden Schlag einzeln entscheiden. Hört das
        # 53er-Modell an der Stelle deutlich mehr Trommel als Snare/Tom (≥ 6 dB), fliegt der GANZE Schlag raus.
        import librosa
        hop = 256
        on = librosa.onset.onset_detect(y=x.mean(1), sr=SR, hop_length=hop, backtrack=True, units="samples")
        def _db(v, i):
            w = v[i:i + int(0.06 * SR)]
            return 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-9) if len(w) else -120.0
        raus_schlaege = []
        for k_, i in enumerate(on):
            if _db(tr, i) - _db(b, i) >= 6.0 and _db(x.mean(1), i) > -60:
                e_ = on[k_ + 1] if k_ + 1 < len(on) else n
                e_ = min(e_, i + int(0.45 * SR))
                a_ = max(0, i - int(0.01 * SR))
                f_ = int(0.005 * SR)
                g = np.ones(n, np.float32)
                g[a_:e_] = 0.0
                g[max(0, a_ - f_):a_] = np.linspace(1, 0, a_ - max(0, a_ - f_))
                g[e_:min(n, e_ + f_)] = np.linspace(0, 1, min(n, e_ + f_) - e_)
                aus *= g[:, None]
                raus_schlaege.append(round(i / SR, 2))
        # 22. Nov 2026 (Mehr-Song-Test): hält das 53er die HAUPT-Snare des Songs für Percussion (Stand The Ghetto: 90 %
        # weg), bleibt die Snare-Spur unverändert – die Haupt-Snare (kräftige Schläge) wird nie abgezogen.
        if teil == "snare":
            xm, am = x.mean(1), aus.mean(1)
            on_s = librosa.onset.onset_detect(y=xm, sr=SR, hop_length=hop, backtrack=True, units="samples")
            pg = np.array([_db(xm, i) for i in on_s])
            kraeftig = [i for i, p_ in zip(on_s, pg) if len(pg) and p_ > pg.max() - 8]
            if kraeftig:
                rest = np.median([_db(am, i) - _db(xm, i) for i in kraeftig])
                info["snare_haupt_rest_db"] = round(float(rest), 1)
                # 25. Nov 2026 (Money Tumble Down): der Schutz ist für Songs, in denen das 53er die echte Snare für
                # „Percussion“ hält (Stand The Ghetto – dort sind keine Congas). Sind an den kräftigen Schlägen
                # aber Congas/Hand-Trommeln deutlich zu hören, SIND die kräftigsten Schläge Trommeln: dann kein
                # Schutz, sondern nur Schläge behalten, die auch die 53er-Snare klar hört.
                cg = s53.get("congas")
                cg_db = None
                if cg and os.path.exists(cg):
                    cgm = _stereo_lesen(cg, n).mean(1)
                    cg_db = float(np.median([_db(cgm, i) for i in kraeftig]))
                    info["congas_an_kraeftigen_db"] = round(cg_db, 1)
                # 26. Nov (Zion Callin, keine Trommeln): Congas bei −44 dB sind nur Übersprechen – erst ab −35 dB echte Trommeln
                if rest < -6.0 and (cg_db is None or cg_db < -35.0):    # mehr als 3/4 der Haupt-Snare wäre weg
                    aus = x.copy(); raus_schlaege = []
                    info["snare_haupt_geschuetzt"] = True
                elif rest < -6.0:
                    aus = x.copy(); raus_schlaege = []
                    on_a = librosa.onset.onset_detect(y=xm, sr=SR, hop_length=hop, backtrack=True, units="samples")
                    Bs = np.array([_db(b, i) for i in on_a]) if len(on_a) else np.zeros(0)
                    ref_b = float(np.percentile(Bs, 95)) if len(Bs) else -120.0
                    kp_ = os.path.join(teile_dir, "kick.flac")      # One Drop: Rim/Snare GENAU mit der Kick = Schlagzeug
                    ko_ = (librosa.onset.onset_detect(y=_stereo_lesen(kp_, n).mean(1), sr=SR, hop_length=hop,
                                                      units="samples", delta=0.2) if os.path.exists(kp_) else np.zeros(0))
                    mit_kick = 0
                    for k_, i in enumerate(on_a):
                        echt = Bs[k_] > ref_b - 15 and Bs[k_] - _db(tr_cg, i) > -15     # die 53er-Snare hört ihn klar
                        if not echt and len(ko_) and np.min(np.abs(ko_ - i)) < 0.025 * SR and _db(xm, i) - _db(tr_cg, i) > -6:
                            echt = True; mit_kick += 1
                        if echt or _db(xm, i) <= -60:
                            continue
                        e_ = min(on_a[k_ + 1] if k_ + 1 < len(on_a) else n, i + int(0.45 * SR))
                        a_ = max(0, i - int(0.01 * SR)); f_ = int(0.005 * SR)
                        g = np.ones(n, np.float32); g[a_:e_] = 0.0
                        g[max(0, a_ - f_):a_] = np.linspace(1, 0, a_ - max(0, a_ - f_))
                        g[e_:min(n, e_ + f_)] = np.linspace(0, 1, min(n, e_ + f_) - e_)
                        aus *= g[:, None]
                        raus_schlaege.append(round(i / SR, 2))
                    info["snare_nur_53er_gestuetzt"] = True
                    info["snare_mit_kick_behalten"] = mit_kick
        raus = x - aus
        e_vor = float(np.sum(x ** 2)) + 1e-12
        info[teil] = {"entfernt_prozent": round(100 * float(np.sum(raus ** 2)) / e_vor, 1),
                      "schlaege_raus": len(raus_schlaege), "zeiten": raus_schlaege[:200]}
        sf.write(os.path.join(neu_dir, teil + ".flac"), aus, SR, subtype="PCM_24")
        sf.write(os.path.join(ziel, f"trommeln_aus_{teil}.flac"), raus, SR, subtype="PCM_24")   # zum Gegenhören
    bericht["trommeln_abgezogen"] = info
    return neu_dir


# ---------------------------------------------- optional: gestimmte Fremd-Trommel
def fremd_trommel_finden(teile_dir):
    """Snare-Spur: Schläge nach Klang gruppieren; die lauteste Gruppe = echte Snare, die anderen
    (leiser + gestimmt) = Fremd-Trommel. Dazu Tom-Schläge mit derselben Tonhöhe bzw. gleichzeitig."""
    import librosa
    from scipy.cluster.hierarchy import fcluster, linkage
    x = d.lade(os.path.join(teile_dir, "snare.flac"))
    m = x.mean(1)
    pk = np.abs(m).max()
    on = librosa.onset.onset_detect(y=m, sr=SR, hop_length=256, units="samples", backtrack=True, delta=0.04)
    R, F = [], []
    for s in on:
        lv = 20 * np.log10(np.abs(m[s:s + int(.05 * SR)]).max() + 1e-9)
        if lv < 20 * np.log10(pk) - 35:
            continue
        seg = m[s + int(.01 * SR):s + int(.15 * SR)]
        if len(seg) < 2048:
            continue
        f0, vf, vp = librosa.pyin(seg, fmin=50, fmax=800, sr=SR, frame_length=2048, hop_length=256, resolution=0.1)
        ok = vf & ~np.isnan(f0)
        f = float(np.nanmedian(f0[ok])) if ok.sum() >= 3 else 0.0
        p = float(np.nanmean(vp[ok])) if ok.sum() >= 3 else 0.0
        g = m[s:s + int(.25 * SR)]
        g = np.pad(g, (0, max(0, int(.25 * SR) - len(g))))
        mf = librosa.feature.mfcc(y=g[:int(.1 * SR)], sr=SR, n_mfcc=13).mean(1)
        h = int(.005 * SR)
        e = 20 * np.log10(np.sqrt((g[:len(g) // h * h].reshape(-1, h) ** 2).mean(1)) + 1e-9)
        t20 = np.argmax(e < e.max() - 20) * 0.005
        cen = librosa.feature.spectral_centroid(y=g[:int(.05 * SR)], sr=SR).mean()
        R.append((s / SR, f, lv, p))
        F.append(np.r_[mf[1:6] / 20, lv / 10, np.log2(max(f, 40) / 100) * (p > 0.3), t20 * 10, np.log2(cen / 1000)])
    if len(F) < 10:
        return {"snare": [], "toms": []}, {"hinweis": "zu wenige Schläge"}
    lab = fcluster(linkage(np.array(F), "ward"), t=5, criterion="maxclust")
    R = np.array(R)
    med = {c: float(np.median(R[lab == c, 2])) for c in set(lab)}
    laut = max(med.values())
    haupt = {c for c, v in med.items() if v >= laut - 6.0}          # echte Snare (auch in mehreren Klanggruppen)
    snare_pegel = float(np.median(R[np.isin(lab, list(haupt)), 2]))
    # laute Schläge sind immer echte Snare, auch wenn sie klanglich in einer anderen Gruppe gelandet sind
    weg_s = [float(t) for (t, f, lv, p), l in zip(R, lab) if l not in haupt and lv < snare_pegel - 6.0]
    ton = [f for (t, f, lv, p), l in zip(R, lab) if l not in haupt and f > 0]
    ton_haupt = float(np.median(ton)) if ton else 0.0
    # Toms: gleiche Tonhöhe wie die Fremd-Trommel oder gleichzeitig
    xt = d.lade(os.path.join(teile_dir, "toms.flac"))
    mt = xt.mean(1)
    pt = np.abs(mt).max()
    weg_t = []
    ws = np.array(weg_s)
    for s in librosa.onset.onset_detect(y=mt, sr=SR, hop_length=256, units="samples", backtrack=True, delta=0.05):
        lv = np.abs(mt[s:s + int(.05 * SR)]).max()
        if lv < pt * 10 ** (-30 / 20):
            continue
        g = kr._grund(mt[s + int(.02 * SR):s + int(.3 * SR)])
        t = s / SR
        gleichzeitig = len(ws) and np.min(np.abs(ws - t)) < 0.03
        gleicher_ton_leise = ton_haupt and abs(12 * np.log2(g / ton_haupt)) < 0.7 and lv < pt * 10 ** (-10 / 20)
        if gleichzeitig or gleicher_ton_leise:
            weg_t.append(t)
    return {"snare": weg_s, "toms": weg_t}, {"snare_entfernt": len(weg_s), "toms_entfernt": len(weg_t),
                                              "ton_hz": round(ton_haupt, 1)}


# ---------------------------------------------------------- 2. Schlag-Karte
def karte_bauen(teile_dir, kit):
    import librosa
    karte = {}
    for teil in ("kick", "snare", "hihat"):
        x = d.lade(os.path.join(teile_dir, f"{teil}.flac"))
        hits = d.schlaege(x, teil)
        if teil == "kick":
            for h in hits:
                h["art"] = "kick"
        elif teil == "snare":
            def fp(m):
                m = np.pad(m[: int(0.06 * SR)], (0, max(0, int(0.06 * SR) - len(m))))
                q = np.log10(librosa.feature.melspectrogram(y=m, sr=SR, n_mels=48, n_fft=2048, hop_length=512).mean(1) + 1e-10)
                return q - q.max()
            cent = {a: np.mean([fp(t["x"].mean(1)) for st in kit[a].values() for t in st], 0) for a in ("snare", "rimshot")}
            xs = x.mean(1)
            for h in hits:
                f = fp(xs[h["start"]:])
                h["art"] = "snare" if np.linalg.norm(f - cent["snare"]) < np.linalg.norm(f - cent["rimshot"]) else "rimshot"
        else:
            lab = d.zwei_gruppen([h["ausklang"] for h in hits]) if hits else []
            lang = np.mean([h["ausklang"] for h, l in zip(hits, lab) if l == 1]) if len(lab) and lab.max() else 0
            kurz = np.mean([h["ausklang"] for h, l in zip(hits, lab) if l == 0]) if len(lab) else 0
            offen_ok = len(lab) and lab.max() == 1 and lang > 0.18 and lang > 2 * kurz
            for h, l in zip(hits, lab):
                h["art"] = "hh_offen" if (offen_ok and l == 1) else "hh_zu"
        karte[teil] = (x, hits)
    x = d.lade(os.path.join(teile_dir, "toms.flac"))
    karte["toms"] = (x, d.schlaege(x, "kick"))
    karte["becken"] = (d.lade(os.path.join(teile_dir, "becken.flac")), [])
    return karte


def hh_ref_automatisch(t, rest_db):
    """Hi-Hat-Bezugsstelle automatisch: 4-s-Fenster mit mind. 6 Schlägen, dessen Median der echten
    HH-Höhen am nächsten an den kräftigsten 3 % aller Fenster liegt (= normal/kräftig gespielt)."""
    kand = []
    for a in np.arange(0, max(0.0, t.max() - 4) + 0.01, 1.0):
        k = (t >= a) & (t < a + 4)
        if k.sum() >= 6:
            kand.append((a, float(np.median(rest_db[k]))))
    if not kand:
        return float(t.min()), float(t.min() + 4)
    ziel = np.percentile([m for _, m in kand], 97)
    a = min(kand, key=lambda am: abs(am[1] - ziel))[0]
    return float(a), float(a + 4)


# ---------------------------------------------------------------- 3. Spielen
def timing_vorbereiten(eingabe, karte, teile, bericht):
    """Timing korrigieren: ein gemeinsames Raster aus den Anschlägen aller gespielten Teile (siehe
    timing_korrektur.py). Rückgabe: Funktion zeit_in_samples -> schub_in_samples."""
    import timing_korrektur as tk
    T, W = [], []
    for teil in teile:
        x, hits = karte[teil]
        if teil == "becken":
            bh = kr.becken_karte(x)
            T += [h["einsatz"] for h in bh]
            W += [10 ** (h["pegel"] / 20) for h in bh]
        else:
            kr.einsatz_setzen(x, hits)
            T += [h["einsatz"] for h in hits]
            W += [10 ** (h["pegel"] / 20) for h in hits]
    if not T:
        return lambda e: 0
    o = np.argsort(T)
    T, W = np.array(T)[o], np.array(W)[o]
    schub, info = tk.raster_schub(T / SR, tk.tempo_schaetzen(d.lade(eingabe).mean(1), SR), W)
    bericht["timing"] = info
    melde(f"✔ Timing: {info.get('verschoben', 0)} Schläge aufs Raster ({info.get('raster', '')})")

    def zu(e):
        i = int(np.searchsorted(T, e))
        best = min((j for j in (i - 1, i) if 0 <= j < len(T)), key=lambda j: abs(T[j] - e), default=None)
        return int(round(schub[best] * SR)) if best is not None and abs(T[best] - e) <= int(0.003 * SR) else 0
    return zu


def neu_spielen(eingabe, teile_dir, ziel, hh_ref=None, weg=None, nur=None, rimshot_note=37, midi_bpm=120.0,
                timing=False, vergleich=False):
    from scipy.signal import butter, sosfiltfilt
    bericht = {}
    KIT = kr.lade_kit()
    # Snare oder Rimshot wird am vollen alten Kit unterschieden (viele Varianten = sicherer); gespielt wird das Kit
    karte = karte_bauen(teile_dir, KIT if kr.BIB else (kr.lade_kit(roots=False) if kr.ROOTS else KIT))
    if kr.ROOTS:
        bericht["kit"] = kr.ROOTS.get("name", "Roots-Reggae-Kit")
    if kr.BIB:
        bericht["kit"] = f"Bibliothek ({len(kr.BIB)} Klänge, je Song die passendsten)"
    # 14. Nov 2026: Reste der Trennung raus – ein Schlag weit unter dem typischen Pegel seiner Teilspur ist kein Schlag
    # (gilt für jede Teilspur; Becken strenger, weil dort leiser Rest sonst als Becken klingt)
    for t_ in ("kick", "hihat", "toms", "becken"):
        x_t, h_t = karte.get(t_, (None, []))
        if not h_t or len(h_t) < 4:
            continue
        pg_ = np.array([h["pegel"] for h in h_t])
        grenze = float(np.percentile(pg_, 75)) - 15 if t_ == "becken" else float(np.median(pg_)) - 24
        gut_ = [h for h in h_t if h["pegel"] >= grenze]
        if len(gut_) < len(h_t):
            bericht.setdefault("reste_entfernt", {})[t_] = len(h_t) - len(gut_)
            karte[t_] = (x_t, gut_)
    x_s, hs = karte.get("snare", (None, []))
    if hs:
        med = float(np.median([h["pegel"] for h in hs]))
        hh_t = np.array([h["start"] for h in karte["hihat"][1]]) if karte.get("hihat") and karte["hihat"][1] else np.zeros(0)
        ms_ = x_s.mean(1)

        def _hf_anteil(h):
            w = ms_[h["start"]:h["start"] + int(0.04 * SR)]
            if len(w) < 256:
                return 0.0
            S = np.abs(np.fft.rfft(w * np.hanning(len(w)))); f = np.fft.rfftfreq(len(w), 1 / SR)
            return float(S[f > 6000].sum() / max(S.sum(), 1e-9))
        an = np.array([_hf_anteil(h) for h in hs]); ref_an = float(np.median(an))
        gut = []
        for h, a_ in zip(hs, an):
            if h["pegel"] < med - 24:
                continue                                  # zu leise für einen echten Schlag: Rest der Trennung
            nahe = len(hh_t) and np.min(np.abs(hh_t - h["start"])) < 0.015 * SR
            if nahe and h["pegel"] < med - 12 and a_ > ref_an + 0.15:
                continue                                  # leise, hell und genau mit der Hi-Hat: Hi-Hat-Übersprechen
            gut.append(h)
        if len(gut) < len(hs):
            bericht["snare_uebersprechen_entfernt"] = len(hs) - len(gut)
        karte["snare"] = (x_s, gut)
    if weg:
        for t, zeiten in weg.items():
            if t in karte and zeiten:
                x, hits = karte[t]
                z = np.array(zeiten) * SR
                vorher = len(hits)
                karte[t] = (x, [h for h in hits if np.min(np.abs(z - h["start"])) > 0.03 * SR])
                bericht.setdefault("fremd_trommel_entfernt", {})[t] = vorher - len(karte[t][1])
    x, hits = karte["toms"]                       # Kick-Übersprechen in der Tom-Spur: tief (< 90 Hz) und zur Kick
    if hits:
        kicks = np.array([h["start"] for h in karte["kick"][1]]) if karte["kick"][1] else np.zeros(0)
        m_ = x.mean(1); vorher = len(hits)
        def _kickecho(h):
            if not len(kicks) or np.min(np.abs(kicks - h["start"])) > 0.04 * SR:
                return False
            return kr._grund(m_[h["start"] + int(.02 * SR):h["start"] + int(.3 * SR)]) < 90.0
        hits = [h for h in hits if not _kickecho(h)]
        karte["toms"] = (x, hits)
        if vorher - len(hits):
            bericht["toms_kick_uebersprechen_entfernt"] = vorher - len(hits)
    x, hits = karte["toms"]                       # Übersprechen in der Tom-Spur: nur nahe der lautesten
    if hits:
        top = max(h["pegel"] for h in hits)
        karte["toms"] = (x, [h for h in hits if h["pegel"] > top - 20])

    roh, treffer = {}, {}
    noten = []                                   # (zeit_s, gm_note, pegel_db, teil) für den MIDI-Export
    schub_von = timing_vorbereiten(eingabe, karte, TEILE if not nur else (nur,), bericht) if timing else None
    for teil in (TEILE if not nur else (nur,)):
        x, hits = karte[teil]
        melde(f"… spiele {teil}")
        if teil == "toms":
            if hits:
                kr.einsatz_setzen(x, hits)
                if schub_von:
                    for h in hits:
                        h["schub"] = schub_von(h["einsatz"])
                y, bericht["toms"] = kr.toms_spielen(len(x), x, hits, kr.tom_bibliothek())
                # Tom-Gruppen wie beim Spielen (Lücke > 1,2 Halbtöne) -> GM-Toms, hoch = 50 ... tief = 41
                gruppen = []
                for h in sorted(hits, key=lambda h: h["ton2"]):
                    if gruppen and 12 * np.log2(h["ton2"] / gruppen[-1][-1]["ton2"]) <= 1.2:
                        gruppen[-1].append(h)
                    else:
                        gruppen.append([h])
                gm = [50, 48, 47, 45, 43, 41]
                for i, g in enumerate(reversed(gruppen)):
                    for h in g:
                        noten.append(((h["einsatz"] + h.get("schub", 0)) / SR, gm[min(i, len(gm) - 1)], h["pegel"], "toms"))
            else:
                y = np.zeros((len(x), 2), np.float32)
        elif teil == "becken":
            bh = kr.becken_karte(x)
            if bh:
                bh = [h for h in bh if h["pegel"] > max(q["pegel"] for q in bh) - 25]
                bh = _becken_uebersprechen(x, bh, karte, bericht)
                _bh_vor = list(bh)
                bh = _becken_echt(teile_dir, bh, bericht)
                # 3. Dez 2026: mit KI-Plan entscheidet nur noch „KI hört ein Becken“ oder „klingt wie ein Becken aus“ –
                # geprüft werden alle Kandidaten (auch die, die die Hi-Hat-/Lautstärke-Regeln oben aussortiert hätten)
                if _ki_becken_zeiten() is not None:
                    _alle = {h["einsatz"]: h for h in _bh_vor + bh}
                    bh = _becken_ki(sorted(_alle.values(), key=lambda h: h["einsatz"]), bericht, eingabe)
            if schub_von:
                for h in bh:
                    h["schub"] = schub_von(h["einsatz"])
            bn = becken_noten(teile_dir, x, bh, bericht)
            if bh and 51 in bn:                          # leise „Ride“-Schläge = Übersprechen -> weg
                grenze = float(np.percentile([h["pegel"] for h in bh], 75)) - 15
                behalten = [i for i, (h, n_) in enumerate(zip(bh, bn)) if not (n_ == 51 and h["pegel"] < grenze)]
                if len(behalten) < len(bh):
                    bericht["ride_uebersprechen_entfernt"] = len(bh) - len(behalten)
                bh = [bh[i] for i in behalten]; bn = [bn[i] for i in behalten]
                if 0 < bn.count(51) < 8:
                    bn = [49 if n_ == 51 else n_ for n_ in bn]
            # 3. Dez 2026: Ride nur mit Beweis – jeder Ride-Schlag muss von der KI als Becken gehört sein, und es braucht
            # ein echtes Ride-Muster (≥ 8 bestätigte Schläge). Sonst ist es Crash (Ride ist im Reggae selten).
            _ki_ok = [bool(h.get("ki_becken")) for h in bh]
            if _ki_ok and any(h.get("ki_becken") is not None for h in bh):
                bn = [49 if (n_ == 51 and not ok_) else n_ for n_, ok_ in zip(bn, _ki_ok)]
                if 0 < bn.count(51) < 8:
                    bn = [49 if n_ == 51 else n_ for n_ in bn]
                bericht["becken_ride_mit_beweis"] = bn.count(51)
            # 3. Dez 2026 (Inhaber, Weg A): mit KI-Plan wählt die Becken-ART eine feste Regel wie ein Schlagzeuger, nicht
            # der Klang der KI-Spur (bei KI-Songs nicht verlässlich): einzeln = Crash; dicht hintereinander (≤ 2 s) im
            # Wechsel Crash → Splash → Ride (voller Schlag). Ohne KI-Plan bleibt alles wie bisher.
            _arten = None
            if bh and _ki_becken_zeiten() is not None:
                _o = sorted(range(len(bh)), key=lambda i_: bh[i_]["einsatz"])
                bh = [bh[i_] for i_ in _o]
                _arten, _klang = _becken_art_wie_schlagzeuger(bh, bericht)
                if _arten:
                    bn = [_BECKEN_ART[a_][2] for a_ in _arten]
            if _arten:
                y, ben = np.zeros((len(x), 2), np.float32), []
                for _art in sorted(set(_arten)):
                    teil_h = [h for h, a_ in zip(bh, _arten) if a_ == _art]
                    y_, b_ = kr.becken_spielen2(len(x), x, teil_h, kr.becken_bibliothek(None, pfade=[_klang[_art]]))
                    y += y_; ben += b_
                ben.sort()
            elif kr.BIB and bh:
                # je Schlag der passendste Klang: Crash-Noten aus Crash/Splash/China, Ride-Noten aus Ride/Ride-Glocke
                libs = {"crash": (kr.bib_pfade(("Crash", "Splash", "China")), (49, 57)),
                        "ride": (kr.bib_pfade(("Ride",)) or kr.bib_pfade(("Ride_Glocke",)) or kr.bib_pfade(("Crash",)), (51,))}
                y, ben = np.zeros((len(x), 2), np.float32), []
                _pc = os.path.join(teile_dir, "crash.flac")      # 20. Nov 2026: Art des Crash nach der Crash-Spur wählen
                _xc = d.lade(_pc) if os.path.exists(_pc) else None
                for _art, (pfade, nn) in libs.items():
                    teil_h = [h for h, n_ in zip(bh, bn) if n_ in nn]
                    if teil_h and pfade:
                        _xq = x
                        if _art == "crash" and _xc is not None:
                            _xq = np.zeros_like(x); _m = min(len(x), len(_xc)); _xq[:_m] = _xc[:_m, :x.shape[1]]
                        y_, b_ = kr.becken_spielen2(len(x), _xq, teil_h, kr.becken_bibliothek(None, pfade=pfade))
                        y += y_; ben += b_
                ben.sort()
            elif kr.ROOTS and bh:
                # Ride-Schläge mit dem Ride-Klang, Crash 1 / Crash 2 mit Crash L / Crash R (Auswahl des Inhabers)
                pf = lambda k: [os.path.join(kr.SAMPLES, p) for p in (kr.ROOTS.get(k) or [])
                                if os.path.isfile(os.path.join(kr.SAMPLES, p))]
                libs = {51: pf("ride") or pf("crash1"), 49: pf("crash1"), 57: pf("crash2") or pf("crash1")}
                y, ben = np.zeros((len(x), 2), np.float32), []
                for note, pfade in libs.items():
                    teil_h = [h for h, n_ in zip(bh, bn) if n_ == note]
                    if teil_h and pfade:
                        y_, b_ = kr.becken_spielen2(len(x), x, teil_h, kr.becken_bibliothek(None, pfade=pfade))
                        y += y_; ben += b_
                ben.sort()
            else:
                y, ben = kr.becken_spielen2(len(x), x, bh, kr.becken_bibliothek(None, ("CrashL", "CrashR")))
            hits = bh
            for h, note in zip(bh, bn):
                noten.append(((h["einsatz"] + h.get("schub", 0)) / SR, note, h["pegel"], "becken"))
            bericht["becken"] = {"anzahl": len(bh), "schlaege(zeit,shot,hoehen_db,abstand)": ben}
        else:
            kr.einsatz_setzen(x, hits)
            if teil == "hihat":
                hits, raus = kr.hh_uebersprechen_weg(x, karte["becken"][0], hits)
                bericht["hihat_becken_uebersprechen_entfernt"] = len(raus)
                if hits:
                    hits = hihat_lautstaerke(eingabe, teile_dir, x, hits, hh_ref, bericht)
                    hits = hihat_ergaenzen(eingabe, teile_dir, hits, bericht, ziel)
            kit_song = copy.deepcopy(KIT) if not kr.BIB else {a_: dict(v_) for a_, v_ in KIT.items()}
            arten = {"kick": ["kick"], "snare": ["snare", "rimshot"], "hihat": ["hh_zu", "hh_offen"]}[teil]
            if kr.BIB:
                arten = {"kick": ["kick"], "snare": ["snare", "rimshot", "ghost"], "hihat": ["hh_zu", "hh_halb", "hh_offen"]}[teil]
                if teil == "snare" and hits:
                    # 14. Nov 2026: je Snare-Trommel des Originals EIN fester Klang (z. B. hohe Intro-Snare + normale
                    # Snare); leise Zwischenschläge bekommen den Klang der Trommel, die gerade gespielt wird
                    arten = ["rimshot"]
                    bericht["snare_klaenge"] = kr.snare_gruppen(kit_song, x, hits)
            oeffnung = None
            if hits and teil == "hihat":
                oeffnung = hh_oeffnung(x, hits, bericht, karte["becken"][0])
                if "hh_halb" in kit_song:              # halboffen / offen auch klanglich (nicht nur im MIDI)
                    for h, (note, cc4) in zip(hits, oeffnung):
                        o = (127 - cc4) / 127
                        h["art"] = "hh_offen" if o >= 0.65 else ("hh_halb" if o >= 0.3 else "hh_zu")
            if hits and kr.BIB:
                bericht.setdefault("klangwahl", {}).update(kr.passend_bib(kit_song, arten, x, hits))
            elif hits and not kr.ROOTS:
                bericht.setdefault("kit_angepasst", {}).update(kr.passend_machen(kit_song, arten, x, hits))
            if hits:
                if schub_von:
                    for h in hits:
                        h["schub"] = schub_von(h["einsatz"])
                y, benutzt = kr.spielen(len(x), hits, kit_song)
                gmn = {"kick": 36, "snare": 38, "rimshot": rimshot_note, "hh_zu": 42, "hh_offen": 46}
                if teil == "hihat":
                    for h, (note, cc4) in zip(hits, oeffnung):
                        noten.append(((h["einsatz"] + h.get("schub", 0)) / SR, note, h["pegel"], teil, cc4))
                else:
                    for h in hits:
                        noten.append(((h["einsatz"] + h.get("schub", 0)) / SR, gmn.get(h.get("art"), 38), h["pegel"], teil))
            else:
                y = np.zeros((len(x), 2), np.float32)
        if kr.BIB and hits and teil in ("kick", "snare", "hihat", "toms"):
            y = _pegel_wie_original(x, y, [h.get("einsatz", h["start"]) + h.get("schub", 0) for h in hits], teil, bericht)
        roh[teil] = y
        treffer[teil] = (x, [h.get("einsatz", h["start"]) + h.get("schub", 0) for h in hits])
        bericht.setdefault("schlaege", {})[teil] = len(hits)
        melde(f"✔ {teil}: {len(hits)} Schläge")
    n = min(len(t) for t in roh.values())
    mix = sum(t[:n, :2] for t in roh.values())
    bericht["nur"] = nur or "alles"
    mix = _begrenzen(mix)                         # Lautstärke wie im Original lassen, nur Spitzen weich abfangen
    os.makedirs(ziel, exist_ok=True)
    out = os.path.join(ziel, "drums_neu.wav")
    sf.write(out, mix, SR, subtype="PCM_24")
    for t in roh:
        sf.write(os.path.join(ziel, f"{t}_neu.flac"), np.clip(roh[t], -1, 1), SR, subtype="PCM_24")
    try:                                           # Gegenprobe (Zahlen immer), Hör-Seite nur auf Wunsch (--vergleich)
        bericht["gegenprobe"] = gegenprobe(roh, treffer, ziel, mit_dateien=vergleich)
    except Exception as e:  # noqa: BLE001
        bericht["gegenprobe"] = {"fehler": str(e)[:200]}
    try:
        bericht["midi"] = midi_schreiben(eingabe, noten, ziel, nur, rimshot_note, midi_bpm)
    except Exception as e:                         # MIDI ist eine Zugabe – Audio-Ergebnis nie daran scheitern lassen
        bericht["midi"] = {"fehler": str(e)}
    json.dump(bericht, open(os.path.join(ziel, "bericht.json"), "w"), indent=1, ensure_ascii=False)
    return out, bericht


def _hoerkopie(x, pfad):
    """Kleine Hörkopie (Mono, 22 kHz, MP3 ~1,5 MB je 5 Min.) – klein, damit sie auch über eine schwache Leitung
    schnell zurückkommt. Ohne MP3-Unterstützung: keine Kopie (nie ein Fehler)."""
    try:
        import librosa
        m = librosa.resample(np.asarray(x, np.float32).mean(1), orig_sr=SR, target_sr=22050)
        sf.write(pfad, np.clip(m, -1, 1), 22050, format="MP3", subtype="MPEG_LAYER_III")
        return True
    except Exception:  # noqa: BLE001
        try:
            os.remove(pfad)
        except OSError:
            pass
        return False


def _becken_uebersprechen(xb, bh, karte, bericht):
    """Becken in den Höhen messen (dort klingt ein Becken). Ein „Becken-Schlag“, bei dem Hi-Hat oder Snare im selben
    Moment genauso laut oder lauter sind (bis 1 dB darunter), ist deren Übersprechen – ebenso alles 20 dB unter dem lautesten Becken.
    Gilt für jede Schlagzeugspur (14. Nov 2026: sonst entstanden Ride-/Becken-Schläge, die im Original nicht da sind)."""
    if not bh:
        return bh
    hb = kr._hf(xb.mean(1))
    andere = [kr._hf(karte[t][0].mean(1)) for t in ("hihat", "snare") if karte.get(t) and karte[t][0] is not None]
    n50 = int(0.05 * SR)

    def _db(v, a):
        w = v[a:a + n50]
        return 10 * np.log10(np.mean(w ** 2) + 1e-14) if len(w) else -140.0
    lv = [_db(hb, h["einsatz"]) for h in bh]
    oben = max(lv)
    gut = [h for h, l_ in zip(bh, lv) if l_ >= oben - 20 and all(_db(v, h["einsatz"]) < l_ - 1 for v in andere)]
    if len(gut) < len(bh):
        bericht["becken_uebersprechen_entfernt"] = len(bh) - len(gut)
    return gut


def _ki_becken_zeiten():
    """3. Dez 2026: Becken-Zeiten aus dem KI-Plan (ADTOF Spur + ganzer Song) oder None, wenn es keinen KI-Plan gibt."""
    p = os.environ.get("HIELTECH_KI_PLAN_JSON")
    if not p or not os.path.isfile(p):
        return None
    try:
        return sorted(float(t) for t in (json.load(open(p)).get("adtof") or {}).get("becken", []))
    except Exception:  # noqa: BLE001
        return None


def _becken_ausklang_db(drums, t):
    """Wie stark fällt das Schlagzeug in den Höhen (5–14 kHz) 0,3 s nach dem Anschlag ab? Echte Becken klingen lange
    aus (wenige dB), Snare/Rim/Hi-Hat, die in die Becken-Spur gerutscht sind, fallen schnell (≥ 15 dB)."""
    a0 = int(t * SR)
    pk = drums[max(0, a0 - int(.01 * SR)):a0 + int(.06 * SR)]
    na = drums[a0 + int(.25 * SR):a0 + int(.35 * SR)]
    if not len(pk) or not len(na):
        return -99.0
    return float(20 * np.log10(np.sqrt(np.mean(na ** 2)) + 1e-9) - 20 * np.log10(np.sqrt(np.mean(pk ** 2)) + 1e-9))


# 3. Dez 2026 (Inhaber, Weg A): Becken-Art wie ein Schlagzeuger. Klänge aus der Bibliothek (Ordner, Datei, GM-Note).
_BECKEN_ART = {"crash": ("Crash", "Cymb01.flac", 49),
               "splash": ("Splash", "Splash_1.3s_AI_3009-1.wav", 55),
               "ride": ("Ride", "Ride_lang_8.9s_AI_3008-5.wav", 51)}     # Ride voll angeschlagen (nicht Kante/Glocke)


def _becken_art_wie_schlagzeuger(bh, bericht, luecke=2.0):
    """Einzelner Becken-Schlag = Crash. Liegen Becken dicht hintereinander (Abstand ≤ luecke s), wechselt der Schlagzeuger
    Crash → Splash → Ride → Crash … Rückgabe (Art je Schlag, {Art: Klang-Pfad}) oder (None, None), wenn der Crash-Klang
    fehlt. Fehlt Splash/Ride, wird dort Crash genommen. bh muss nach Zeit sortiert sein. Gilt für jeden Song."""
    wurzel = os.path.join(kr.BIB_DIR, "Akustik")
    klang = {a_: os.path.join(wurzel, o_, f_) for a_, (o_, f_, _n) in _BECKEN_ART.items()}
    if not os.path.isfile(klang["crash"]):
        return None, None
    folge = [a_ if os.path.isfile(klang[a_]) else "crash" for a_ in ("crash", "splash", "ride")]
    arten, k, vor = [], 0, None
    for h in bh:
        t = h["einsatz"] / SR
        k = k + 1 if vor is not None and t - vor <= luecke else 0
        arten.append(folge[k % 3]); vor = t
    bericht["becken_art_wie_schlagzeuger"] = [[round(h["einsatz"] / SR, 2), a_] for h, a_ in zip(bh, arten)]
    return arten, klang


def _tamburin_deckt_hihat(hoch):
    """4. Dez 2026: Sonderfall „Tamburin deckt die Hi-Hat zu“ (wie hh_stil.py): das 53er-Tamburin ist hörbar (höchstens
    20 dB unter den Höhen 5–14 kHz der Schlagzeugspur) und die 53er-Hi-Hat fehlt (mindestens 20 dB darunter). Ohne
    53er-Spuren oder Höhen: kein Sonderfall."""
    if hoch is None:
        return False
    try:
        d53 = json.loads(os.environ.get("HIELTECH_S53_JSON") or "{}")
        if not d53.get("tambourine") or not d53.get("hh"):
            return False
        r = lambda x_: float(np.sqrt(np.mean(np.asarray(x_, float) ** 2))) + 1e-12
        ref = r(hoch)
        tb = r(d.lade(d53["tambourine"]).mean(1)); hh = r(d.lade(d53["hh"]).mean(1))
        return bool(20 * np.log10(tb / ref) > -20 and 20 * np.log10(hh / ref) <= -20)
    except Exception:  # noqa: BLE001
        return False


def _becken_ki(bh, bericht, eingabe=None):
    """3. Dez 2026 (Inhaber: „Ride die ganze Zeit, im Original nicht da“): bei KI-Songs liefert die Trennung in der
    Ride-/Crash-Spur viel Übersprechen (Hi-Hat, Shaker). Ein Becken wird nur gespielt, wenn die KI (ADTOF) dort ein Becken
    hört (± 80 ms) – oder wenn es klar laut ist (höchstens 6 dB unter dem kräftigsten Becken des Songs), damit kein echter
    Crash verloren geht, den die KI überhört. Ohne KI-Plan bleibt alles wie bisher. Gilt für jeden Song."""
    K = _ki_becken_zeiten()
    if K is None or not bh:
        return bh
    K = np.array(K)
    oben = max(h["pegel"] for h in bh)
    # Ausklang-Prüfung (3. Dez 2026, Jah people Teil 2): ohne KI-Bestätigung muss ein Becken auch wie ein Becken
    # ausklingen – 0,3 s nach dem Anschlag höchstens 12 dB leiser in den Höhen der Schlagzeugspur
    hoch = None
    if eingabe and os.path.isfile(str(eingabe)):
        try:
            import scipy.signal as _sg
            _x = d.lade(eingabe).mean(1)
            _b, _a = _sg.butter(4, [5000 / (SR / 2), 14000 / (SR / 2)], "band")
            hoch = _sg.filtfilt(_b, _a, _x)
        except Exception:  # noqa: BLE001
            hoch = None
    # 4. Dez 2026 (Inhaber, Mama Afrika Calling Teil 2: 32 Becken, die KI hört 5): deckt ein Tamburin die Hi-Hat zu
    # (wie im Hi-Hat-Sonderfall: 53er-Tamburin hörbar, 53er-Hi-Hat fehlt), hält das Tamburin die Höhen dauernd oben – die
    # Ausklang-Prüfung hält dann fast jeden Schlag für ein Becken. In diesem Fall zählt nur, was die KI als Becken hört.
    deckt = _tamburin_deckt_hihat(hoch)
    bericht["becken_tamburin_sonderfall"] = deckt
    if deckt:                    # Feinschliff + Schlag für Schlag: alle KI-Becken bis zum Schluss durchreichen
        os.environ["HIELTECH_TAMBURIN_SONDERFALL"] = "1"
    gut, kurz = [], []
    for h in bh:
        t = h["einsatz"] / SR
        nah = bool(len(K)) and float(np.min(np.abs(K - t))) <= 0.08
        h["ki_becken"] = nah
        if nah:
            gut.append(h); continue
        if deckt:
            kurz.append(round(t, 2)); continue
        # ohne KI-Bestätigung: klingt es wie ein Becken aus? (nach 0,3 s höchstens 12 dB leiser, nicht lauter werdend –
        # lauter werdend heißt: dort beginnt etwas anderes, kein Becken-Schlag)
        ak = _becken_ausklang_db(hoch, t) if hoch is not None else (0.0 if h["pegel"] >= oben - 6 else -99.0)
        if -12 <= ak <= 3:
            gut.append(h); continue
        kurz.append(round(t, 2))
    # Sonderfall: hört die KI ein Becken, ohne dass ein Kandidat ≤ 80 ms daneben liegt (Mama Afrika Teil 2: KI-Becken
    # 0,42–0,48 s neben den Kandidaten), wird der nächste Kandidat (≤ 0,5 s) auf die KI-Zeit gelegt – gespielt wird genau
    # dort, wo die KI das Becken hört.
    if deckt and len(K):
        for k_ in K:
            if any(abs(h["einsatz"] / SR - k_) <= 0.08 for h in gut):
                continue
            kand = [h for h in bh if abs(h["einsatz"] / SR - k_) <= 0.5]
            if kand:
                h2 = dict(min(kand, key=lambda h: abs(h["einsatz"] / SR - k_)))
                h2["einsatz"] = int(round(k_ * SR)); h2["ki_becken"] = True
                gut.append(h2)
    # zwei Kandidaten auf einem Becken-Schlag (≤ 0,3 s) → einer (der kräftigere)
    gut.sort(key=lambda h: h["einsatz"]); ein = []
    for h in gut:
        if ein and h["einsatz"] - ein[-1]["einsatz"] <= int(.3 * SR):
            if h["pegel"] > ein[-1]["pegel"]:
                ein[-1] = h
            continue
        ein.append(h)
    bericht["becken_ki"] = {"ki_becken": len(K), "bestaetigt": sum(h["ki_becken"] for h in ein),
                            "ohne_ki_mit_ausklang": sum(not h["ki_becken"] for h in ein),
                            "gespielt": [round(h["einsatz"] / SR, 2) for h in ein], "entfernt_ohne_ausklang": kurz}
    return ein


def _becken_echt(teile_dir, bh, bericht):
    """20. Nov 2026 (Rise Up, App-Trennung): nur echte Becken spielen. (1) Schläge mehr als 12 dB unter dem kräftigsten
    Becken des Songs sind Übersprechen. (2) Ein Schlag, der nur in der Ride-Spur steckt, während die Hi-Hat-Spur im selben
    Moment fast genauso laut ist, ist durchgerutschte Hi-Hat – kein Becken. (3) Ebenso ein „Crash“, bei dem die
    Hi-Hat-Spur im selben Moment klar lauter ist."""
    pc = os.path.join(teile_dir, "crash.flac")
    if os.path.exists(pc):
        # Crash-Schläge direkt aus der Crash-Spur der Trennung (Zeitpunkt + Art wie im Original): kräftig (bis 12 dB unter
        # dem stärksten) und je Sekunde nur einer – auch wenn Snare oder Hi-Hat im selben Moment mitspielen
        xc = d.lade(pc)
        ck = kr.becken_karte(xc)
        if ck:
            top_c = max(h["pegel"] for h in ck)
            ck = [h for h in ck if h["pegel"] >= top_c - 12]
            sel = []
            for h in sorted(ck, key=lambda h: -h["pegel"]):
                if all(abs(h["einsatz"] - q["einsatz"]) > SR for q in sel):
                    sel.append(h)
            nur_ride = [h for h in bh if all(abs(h["einsatz"] - q["einsatz"]) > 0.3 * SR for q in sel)]
            bh = sorted(sel, key=lambda h: h["einsatz"]) + nur_ride
            bh.sort(key=lambda h: h["einsatz"])
            crash_ein = {h["einsatz"] for h in sel}
        else:
            crash_ein = set()
    else:
        crash_ein = set()
    if not bh:
        return bh
    oben = max(h["pegel"] for h in bh)
    def lv(name):
        p = os.path.join(teile_dir, name + ".flac")
        return kr._hf(d.lade(p).mean(1)) if os.path.exists(p) else None
    cr, ri, hh = lv("crash"), lv("ride"), lv("hihat")
    n50 = int(0.05 * SR)
    def spitze(v, a):
        return 20 * np.log10(np.abs(v[a:a + n50]).max() + 1e-9) if v is not None and len(v[a:a + n50]) else -140.0
    gut, raus = [], []
    for h in bh:
        a = h["einsatz"]
        c_, r_, h_ = spitze(cr, a), spitze(ri, a), spitze(hh, a)
        ride_hh = ri is not None and r_ > c_ + 3 and h_ >= r_ - 10        # nur „Ride“, aber eigentlich Hi-Hat
        crash_hh = cr is not None and hh is not None and r_ <= c_ + 3 and c_ < h_ - 3   # Hi-Hat lauter als das „Crash“
        if h["einsatz"] in crash_ein:
            gut.append(h); continue                                   # aus der Crash-Spur: echt
        if h["pegel"] < oben - 12 or ride_hh or crash_hh:
            raus.append(round(a / SR, 2))
        else:
            gut.append(h)
    if raus:
        bericht["becken_unecht_entfernt"] = raus
    return gut


def _pegel_wie_original(x, y, zeiten, teil, bericht):
    """Gleiche Lautheit wie das Original: Energie der ersten 40 ms je Schlag (nicht nur die Spitze) vergleichen und die
    ganze Teilspur um den Median-Unterschied angleichen (höchstens ±10 dB)."""
    n = int(0.04 * SR)
    d = []
    for q in zeiten:
        if 0 <= q < len(x) - n:
            o = np.sqrt(np.mean(x[q:q + n] ** 2)); w = np.sqrt(np.mean(y[q:q + n] ** 2))
            if o > 1e-6 and w > 1e-6:
                d.append(20 * np.log10(o / w))
    if len(d) < 4:
        return y
    k = float(np.clip(np.median(d), -10, 10))
    bericht.setdefault("pegel_angeglichen_db", {})[teil] = round(k, 1)
    return y * np.float32(10 ** (k / 20)) if abs(k) >= 0.5 else y


def _begrenzen(x, decke=0.97):
    """Spitzen-Begrenzer (5 ms Vorlauf, 80 ms Rücklauf): nur die Stellen über der Decke werden leiser, der Rest bleibt
    so laut wie gespielt (früher wurde die ganze Spur abgesenkt -> alles zu leise)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    a = np.abs(x).max(1)
    if a.max() <= decke:
        return x
    g = np.minimum(1.0, decke / np.maximum(a, 1e-9))
    vor = int(0.005 * SR)
    g = -maximum_filter1d(-g, size=2 * vor + 1)                   # Minimum im Fenster: rechtzeitig absenken
    g = np.minimum(g, uniform_filter1d(g, size=int(0.08 * SR)))   # langsam zurück
    g = uniform_filter1d(g, size=vor)
    y = x * g[:, None]
    return np.clip(y, -decke, decke)


def gegenprobe(roh, treffer, ziel, mit_dateien=False):
    """Je Element: neue Spur gegen die Original-Teilspur – getroffene Schläge (±30 ms), Abweichung, Lautstärke.
    Legt die Original-Teilspuren und eine Hör-Seite (vergleich.html) zum Gegenhören in den Ergebnis-Ordner."""
    import librosa
    erg, hoer = {}, {}
    for t, y in roh.items():
        x, zeiten = treffer.get(t, (None, []))
        if x is None:
            continue
        hoer[t] = _hoerkopie(x, os.path.join(ziel, f"original_{t}.mp3")) if mit_dateien else False
        if not zeiten:
            erg[t] = {"original_schlaege": 0}
            continue
        on = librosa.onset.onset_detect(y=y.mean(1), sr=SR, hop_length=128, units="samples", backtrack=True)
        z = np.array(zeiten)
        ab = np.array([np.min(np.abs(on - q)) for q in z]) / SR if len(on) else np.full(len(z), 9.0)
        ok = ab <= 0.03
        lo = [20 * np.log10(np.abs(x[q:q + int(.05 * SR)]).max() + 1e-9) for q in z]
        ln = [20 * np.log10(np.abs(y[q:q + int(.05 * SR)]).max() + 1e-9) for q in z]
        d = np.array(ln) - np.array(lo)
        erg[t] = {"original_schlaege": int(len(z)), "getroffen_prozent": round(float(ok.mean() * 100), 1),
                  "abweichung_ms": round(float(np.median(ab[ok]) * 1000), 1) if ok.any() else None,
                  "lautstaerke_unterschied_db": round(float(np.median(d - np.median(d))), 1),
                  "lautstaerke_streuung_db": round(float(np.std(d)), 1)}
    zeilen = "".join(
        f"<tr><td>{ {'kick': 'Kick', 'snare': 'Snare', 'hihat': 'Hi-Hat', 'toms': 'Toms', 'becken': 'Becken'}.get(t, t)}</td><td>" + (f"<audio controls preload='none' src='original_{t}.mp3'></audio>" if hoer.get(t) else "–")
        + "</td>"
        f"<td><audio controls preload='none' src='{t}_neu.flac'></audio></td>"
        f"<td>{v.get('getroffen_prozent', '–')} %</td><td>{v.get('abweichung_ms', '–')} ms</td></tr>"
        for t, v in erg.items())
    if not mit_dateien:
        return erg
    with open(os.path.join(ziel, "vergleich.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><html lang='de'><head><meta charset='utf-8'><title>Schlagzeug: Original und neu</title>"
                "<style>body{background:#12141a;color:#e8eaf0;font:15px -apple-system,system-ui,sans-serif;padding:20px}"
                "td,th{padding:6px 10px;border-bottom:1px solid #2a2f3c;text-align:left}audio{width:260px}</style></head>"
                "<body><h2>Schlagzeug: Original-Teilspur und neu, je Element</h2><table><tr><th>Element</th>"
                "<th>Original (getrennt)</th><th>Neu</th><th>Schläge getroffen</th><th>Abweichung</th></tr>"
                + zeilen + "</table></body></html>")
    return erg


def becken_noten(teile_dir, xb, hits, bericht):
    """Je Becken-Schlag die GM-Note: Ride 51, wenn die Ride-Spur dort in den Höhen klar lauter ist als die
    Crash-Spur; bei den Crashs 49/57 nur, wenn eindeutig zwei verschiedene Becken (Klangfarbe) zu hören sind."""
    if not hits:
        return []
    noten = [49] * len(hits)
    pr, pc = os.path.join(teile_dir, "ride.flac"), os.path.join(teile_dir, "crash.flac")
    if os.path.exists(pc):
        cr = d.lade(pc)
        ri = d.lade(pr) if os.path.exists(pr) else None
        if ri is None:                                   # becken = ride + crash
            n = min(len(xb), len(cr))
            ri = xb[:n] - cr[:n]
        hc, hr = kr._hf(cr.mean(1)), kr._hf(ri.mean(1))
        for i, h in enumerate(hits):
            w = slice(h["einsatz"], h["einsatz"] + int(0.3 * SR))
            lc = 10 * np.log10(np.mean(hc[w] ** 2) + 1e-14)
            lr = 10 * np.log10(np.mean(hr[w] ** 2) + 1e-14)
            if lr > lc + 10:                             # 13. Nov 2026: strenger (6 -> 10 dB) – Ride ist im Reggae selten
                noten[i] = 51
        if 0 < noten.count(51) < 8:                     # einzelne „Ride“-Schläge sind kein Ride-Muster -> Crash
            noten = [49 if n_ == 51 else n_ for n_ in noten]
        # zwei Crash-Becken? Klangfarbe (Schwerpunkt) muss klar in zwei Gruppen zerfallen
        import librosa
        m = cr.mean(1)
        idx = [i for i, n_ in enumerate(noten) if n_ == 49]
        cen = []
        for i in idx:
            a = hits[i]["einsatz"]
            g = m[a + int(0.02 * SR):a + int(0.4 * SR)]
            S = np.abs(librosa.stft(g, n_fft=4096, hop_length=1024)).mean(1)
            f = librosa.fft_frequencies(sr=SR, n_fft=4096)
            cen.append(np.log2((S * f).sum() / max(S.sum(), 1e-12)))
        zwei = False
        if len(cen) >= 6:
            c = np.array(cen)
            o = np.sort(c)
            j = int(np.argmax(np.diff(o)[2:-2])) + 2 if len(o) > 5 else 0
            if 3 <= j + 1 <= len(o) - 3:
                grenze = (o[j] + o[j + 1]) / 2
                lo, hi = c[c < grenze], c[c >= grenze]
                streu = np.sqrt((lo.var() * len(lo) + hi.var() * len(hi)) / len(c)) + 1e-9
                zwei = (hi.mean() - lo.mean()) > max(np.log2(1.12), 4 * streu)
                if zwei:
                    for i, ci in zip(idx, c):
                        noten[i] = 49 if ci >= grenze else 57        # helleres = Crash 1, dunkleres = Crash 2
    bericht["becken_midi"] = {"ride": noten.count(51), "crash1": noten.count(49), "crash2": noten.count(57),
                              "ride_crash_spuren": os.path.exists(pc)}
    return noten


def _steigung(t, e, ersatz):
    """Gerade durch die Messpunkte (dB/s). 24. Nov 2026: neuer Song brach nach 40 min mit „SVD did not converge“
    ab – ungültige Werte (NaN/unendlich) werden jetzt ausgelassen, und klappt es trotzdem nicht, gilt `ersatz`."""
    t = np.asarray(t, np.float64); e = np.asarray(e, np.float64)
    ok = np.isfinite(t) & np.isfinite(e)
    if ok.sum() < 2:
        return ersatz
    try:
        k = float(np.polyfit(t[ok], e[ok], 1)[0])
        return k if np.isfinite(k) else ersatz
    except (np.linalg.LinAlgError, ValueError):
        return ersatz


def hh_oeffnung(x, hits, bericht, xb=None):
    """Öffnung jeder Hi-Hat aus dem Abklingen der Höhen bis zum nächsten Schlag:
    zu ≈ −250 dB/s, offen ≈ −20 dB/s. Ergebnis je Schlag (GM-Note, CC4): CC4 127 = zu, 0 = offen
    (so lesen es EZdrummer, Superior Drummer, Addictive Drums). Note 42 bis halboffen, ab weit offen 46,
    damit auch Plugins ohne CC4 (Logic Drum Kit Designer) richtig klingen."""
    hf = np.nan_to_num(kr._hf(x.mean(1)), nan=0.0, posinf=0.0, neginf=0.0)
    hb = np.nan_to_num(kr._hf(xb.mean(1)), nan=0.0, posinf=0.0, neginf=0.0) if xb is not None else None
    k = int(0.005 * SR)
    aus = []
    unsicher = 0
    for i, h in enumerate(hits):
        a = h["einsatz"]
        nx = hits[i + 1]["einsatz"] if i + 1 < len(hits) else a + SR
        seg = hf[a:min(nx - k, a + int(0.25 * SR))]
        n = len(seg) // k
        if n >= 6:
            e = 20 * np.log10(np.sqrt((seg[:n * k].reshape(n, k) ** 2).mean(1)) + 1e-9)
            p = int(np.argmax(e[:6]))
            steigung = _steigung(np.arange(n - p) * 0.005, e[p:], -250.0)   # 24. Nov: nie mehr Absturz (SVD)
            o = float(np.clip((steigung + 180.0) / (180.0 - 40.0), 0.0, 1.0))   # −180 dB/s zu … −40 dB/s offen
            # langer Ausklang nur glauben, wenn er wirklich von der Hi-Hat kommt: nicht wieder ansteigend
            # (= nächster/anderer Schlag) und klar (12 dB) über dem Becken, das in die HH-Spur hineinklingt
            if o > 0:
                m0 = min(int(0.04 * SR), len(seg) // 2)
                lh = 10 * np.log10(np.mean(seg[m0:] ** 2) + 1e-14)
                lb = 10 * np.log10(np.mean(hb[a + m0:a + len(seg)] ** 2) + 1e-14) if hb is not None else -999
                if steigung > 0 or lh < lb + 12:
                    o = 0.0
                    unsicher += 1
        else:
            o = 0.0                                       # zu kurz zum Messen: sehr schnell gespielt = zu
        if h.get("art") == "hh_offen":
            o = max(o, 0.8)
        aus.append((46 if o >= 0.65 else 42, int(round(127 * (1 - o)))))
    oe = np.array([127 - c for _, c in aus]) / 127 if aus else np.zeros(0)
    bericht["hihat_midi"] = {"zu": int((oe < 0.3).sum()), "halboffen": int(((oe >= 0.3) & (oe < 0.65)).sum()),
                             "offen": int((oe >= 0.65).sum()), "becken_ausklang_ignoriert": unsicher}
    return aus


GM_NAMEN = {36: "Kick", 37: "Rimshot (Side Stick)", 38: "Snare", 41: "Tom tief (Standtom)", 42: "Hi-Hat zu",
            43: "Tom tief", 45: "Tom mittel", 46: "Hi-Hat offen", 47: "Tom mittel-hoch", 48: "Tom hoch",
            49: "Crash 1", 50: "Tom sehr hoch", 57: "Crash 2", 40: "Rimshot (echt)", 51: "Ride",
            44: "Hi-Hat Fuß zu (Foot Close)", 52: "China", 55: "Splash"}


def _tempo_schaetzen(eingabe):
    import librosa
    y, sr = librosa.load(eingabe, sr=22050, mono=True, duration=240)
    t = float(librosa.feature.tempo(y=y, sr=sr, start_bpm=90)[0])
    while t > 160:
        t /= 2
    while t < 60:
        t *= 2
    return round(t, 2)


def midi_schreiben(eingabe, noten, ziel, nur=None, rimshot_note=37, midi_bpm=120.0, name_datei="drums_neu", titel=None):
    """Schreibt die gespielte Schlag-Karte als General-MIDI-Schlagzeug (Kanal 10): exakte Zeiten,
    Velocity aus der Lautstärke im Original (je Element skaliert). Ohne Zusatz-Bibliothek."""
    import struct
    if not noten:
        return {"hinweis": "keine Schläge"}
    # Logic übernimmt beim Hineinziehen das Datei-Tempo NICHT, sondern spielt die Takte im Projekttempo.
    # Darum Standard 120 BPM (= neues Logic-Projekt): dann liegt das MIDI genau unter dem Audio.
    # Wer das echte Song-Tempo einträgt (und Logic darauf stellt), bekommt zusätzlich das richtige Taktraster.
    tempo = round(float(midi_bpm), 3) if midi_bpm and midi_bpm > 0 else 120.0
    try:
        geschaetzt = _tempo_schaetzen(eingabe)
    except Exception:
        geschaetzt = None
    ppq = 960
    tick = lambda s: int(round(s * tempo / 60.0 * ppq))  # noqa: E731
    vel = {}
    for teil in {n[3] for n in noten}:
        p = np.array([n[2] for n in noten if n[3] == teil and not (len(n) > 5 and n[5])])   # feste Velocity zählt nicht
        p95 = float(np.percentile(p, 95))
        vel[teil] = p95
    ev = []
    for t, note, pegel, teil, *rest in noten:
        v = int(np.clip(round(127 + 3.0 * (pegel - vel[teil])), 15, 127))
        if len(rest) > 1 and rest[1]:                               # feste Velocity (z. B. Hi-Hat Fuß zu)
            v = int(rest[1])
        if rest and rest[0] is not None:                            # Hi-Hat-Öffnung (CC4) direkt vor dem Schlag
            ev.append((tick(t), 0xB9, 4, int(rest[0])))
        ev.append((tick(t), 0x99, note, v))
        ev.append((tick(t) + ppq // 8, 0x89, note, 0))            # 1/32 lang – Schlagzeug klingt sowieso aus
    reihe = {0x89: 0, 0xB9: 1, 0x99: 2}
    ev.sort(key=lambda e: (e[0], reihe[e[1]]))
    def vlq(n):
        b = [n & 0x7F]
        n >>= 7
        while n:
            b.insert(0, (n & 0x7F) | 0x80)
            n >>= 7
        return bytes(b)
    def spur(daten):
        return b"MTrk" + struct.pack(">I", len(daten)) + daten
    usek = int(round(60_000_000 / tempo))
    t0 = b"\x00\xff\x51\x03" + usek.to_bytes(3, "big") + b"\x00\xff\x58\x04\x04\x02\x18\x08" + b"\x00\xff\x2f\x00"
    name = titel or ("Schlagzeug repariert" + (f" ({nur})" if nur else ""))
    nb = name.encode("utf-8")
    d = b"\x00\xff\x03" + vlq(len(nb)) + nb
    letzt = 0
    for tk, st, note, v in ev:
        d += vlq(tk - letzt) + bytes([st, note, v])
        letzt = tk
    d += b"\x00\xff\x2f\x00"
    datei = os.path.join(ziel, f"{name_datei}.mid")
    with open(datei, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, 2, ppq) + spur(t0) + spur(d))
    # Notenliste (wie bei den anderen Schlagzeug-MIDIs der App)
    from collections import Counter
    c = Counter(n[1] for n in noten)
    zeilen = [f"{name} – MIDI-Notenliste (General MIDI, Kanal 10), MIDI-Tempo {tempo:g} BPM", ""]
    zeilen += [f"Note {k:3d}  {GM_NAMEN.get(k, '?'):22s} {c[k]:5d} Schläge" for k in sorted(c)]
    zeilen += ["", "Passt direkt zu EZdrummer 3 / Logic Drum Kit Designer (Kick 36, Snare 38, Hi-Hat 42/46, Crash 49/57, Ride 51).",
               ("Hi-Hat: zu = Note 42, halb offen/offen = Note 46 (Open), danach schließt der Fuß mit Note 44 (Foot Close) –"
                if any(n[1] == 44 for n in noten) or any(n[1] == 46 for n in noten) else "Hi-Hat: zu = Note 42."),
               ("wie in Logic Drummer/Drum Kit Designer (z. B. SoCal) gespielt." if any(n[1] == 46 for n in noten) else ""),
               f"Rimshot liegt auf Note {rimshot_note} ({'echter Rimshot' if rimshot_note == 40 else 'GM Side Stick'}).",
               "",
               f"WICHTIG Tempo: Die Datei ist mit {tempo:g} BPM geschrieben. Logic-Projekt auf {tempo:g} BPM stellen,",
               "dann liegt das MIDI genau unter dem Audio (Logic übernimmt das Tempo der Datei beim Hineinziehen nicht).",
               (f"Automatisch geschätztes Song-Tempo: {geschaetzt:g} BPM (nur als Hinweis, kann daneben liegen)." if geschaetzt else "")]
    with open(os.path.join(ziel, f"{name_datei}_Notenliste.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(zeilen) + "\n")
    return {"datei": datei, "tempo_bpm": tempo, "tempo_geschaetzt": geschaetzt, "noten": len(noten)}



def _gm_note_alt(ziel):
    """Noten von Stand G (dessen drums_neu.mid) – liefert Becken-Art und Rimshot je Zeitpunkt."""
    import struct
    p = os.path.join(ziel, "drums_neu.mid")
    try:
        b = open(p, "rb").read()
    except OSError:
        return []
    ppq = struct.unpack(">H", b[12:14])[0]; i = 14; tempo = 500000; out = []
    while i < len(b) and b[i:i + 4] == b"MTrk":
        L = struct.unpack(">I", b[i + 4:i + 8])[0]; d = b[i + 8:i + 8 + L]; i += 8 + L; j = 0; tk = 0; st = 0
        while j < len(d):
            v = 0
            while True:
                c = d[j]; j += 1; v = (v << 7) | (c & 0x7F)
                if not c & 0x80:
                    break
            tk += v
            if d[j] == 0xFF:
                typ = d[j + 1]; j += 2; ln = 0
                while True:
                    c = d[j]; j += 1; ln = (ln << 7) | (c & 0x7F)
                    if not c & 0x80:
                        break
                if typ == 0x51:
                    tempo = int.from_bytes(d[j:j + 3], "big")
                j += ln; continue
            if d[j] & 0x80:
                st = d[j]; j += 1
            if st & 0xF0 in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                a1, a2 = d[j], d[j + 1]; j += 2
                if st & 0xF0 == 0x90 and a2 > 0:
                    out.append((tk * tempo / 1e6 / ppq, a1))
            else:
                j += 1
    return out


def _tom_note(hz):
    for grenze, note in ((70, 41), (85, 43), (100, 45), (125, 47), (150, 48)):
        if hz < grenze:
            return note
    return 50


KI_SPUR_TEIL = {"01_Kick": "kick", "02_Snare": "snare", "03_Snare_hoch": "snare", "04_Rim": "snare", "05_Toms": "toms",
                "06_HiHat": "hihat", "11_Becken": "becken"}


def ki_kombi(eingabe, teile_dir, plan, song, ziel, out, sfs_gespielt, rimshot_note, midi_bpm, bericht):
    """2. Dez 2026: bewährte Kette + KI-Plan. Kick/Rim/Snare: kit_paket.py (ADTOF hört, Akustik-Set ai_kit).
    Hi-Hat: hh_stil.py (24 eigene Stile, durchgehend, Pause nur wo wirklich keine Hi-Hat). Toms/Becken: unverändert
    aus der bewährten Kette. Alles zusammen so laut wie der ganze Song."""
    import subprocess
    import tempfile
    import shutil
    td = tempfile.mkdtemp(prefix="ki_kombi_")
    kit = os.path.join(kr.SAMPLES, "ai_kit")
    info = {}
    try:
        alt = {t: os.path.join(ziel, f"{t}_neu.flac") for t in TEILE}
        hh_wav = alt["hihat"]; hh_ev = None
        try:
            import hh_stil
            # 3. Dez 2026: Stil nach Schlägen, tempo-unabhängig, Hi-Hat spielt durch (hh_stil.ausfuehren_d)
            hb = hh_stil.ausfuehren_d(eingabe, teile_dir, plan, os.path.join(kit, "HiHat_Stile_Muster.json"), kit,
                                      os.path.join(td, "hihat_stil.wav"), melde=melde)
            hh_wav = os.path.join(td, "hihat_stil.wav"); hh_ev = hb.pop("_events", None)
            info["hihat"] = hb; info["hihat_stile"] = hb.get("stile_im_song")
        except Exception as e:  # noqa: BLE001 – Hi-Hat der bewährten Kette bleibt
            info["hihat"] = {"fehler": str(e)[:200], "genommen": "bewährte Methode"}
            # 3. Dez 2026: nicht still zurückfallen – deutlich melden (App-Meldung + Bericht)
            melde(f"⚠ Hi-Hat nach Stil fehlgeschlagen ({str(e)[:120]}) – bewährte Hi-Hat genommen")
        env = dict(os.environ, KI_PLAN=plan, EXTERN_HIHAT=hh_wav, EXTERN_BECKEN=alt["becken"], EXTERN_TOMS=alt["toms"],
                   EXTERN_KICK=alt["kick"])
        if song and os.path.isfile(song):
            env["LAUT_SONG"] = song
        r = subprocess.run([sys.executable, os.path.join(HIER, "kit_paket.py"), eingabe, teile_dir, kit, td],
                           env=env, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            # 2. Dez 2026 (Inhaber: Hi-Hat klang nicht nach den eigenen Stilen): scheitert Kick/Snare aus der KI,
            # bleibt die Stil-Hi-Hat trotzdem drin – Kick/Snare/Toms/Becken dann wie aus der bewährten Kette.
            if hh_ev is None:
                raise RuntimeError((r.stderr or r.stdout)[-400:])
            info["kit"] = {"fehler": (r.stderr or r.stdout)[-300:], "genommen": "bewährte Kette, Hi-Hat nach Stil"}
            info.update(_nur_hihat_stil(ziel, out, hh_wav, hh_ev, eingabe, sfs_gespielt, rimshot_note, midi_bpm, bericht))
            return info
        kb = json.load(open(os.path.join(td, "bericht.json"), encoding="utf-8"))
        info["kit"] = {k: kb.get(k) for k in ("kick", "snare_grund", "snare", "snare_von_ki_ergaenzt", "lautheit",
                                              "element_lautstaerke_korrektur_db", "ki_plan")}
        sp = os.path.join(td, "spuren")
        mix, _ = sf.read(os.path.join(sp, "00_Schlagzeug_komplett.wav"), always_2d=True)
        neu = {t: np.zeros((len(mix), 2)) for t in TEILE}
        for f in sorted(os.listdir(sp)):
            k = os.path.splitext(f)[0]
            if k in KI_SPUR_TEIL:
                y, _ = sf.read(os.path.join(sp, f), always_2d=True)
                n_ = min(len(y), len(mix)); neu[KI_SPUR_TEIL[k]][:n_] += y[:n_, :2]
        sf.write(out, mix, SR, subtype="PCM_24")
        for t, y in neu.items():
            sf.write(os.path.join(ziel, f"{t}_neu.flac"), y.astype(np.float32), SR, subtype="PCM_24")
        for f in ("02_Snare.wav", "03_Snare_hoch.wav", "04_Rim.wav"):     # feine Snare-Spuren zum Weiterbearbeiten
            if os.path.isfile(os.path.join(sp, f)):
                shutil.copy2(os.path.join(sp, f), os.path.join(ziel, "ki_" + f))
        # MIDI aus genau dem, was klingt
        gesp = {}
        for spur, an, g, name, hz in json.load(open(os.path.join(td, "gespielt.json"))):
            t = KI_SPUR_TEIL.get(spur)
            if t == "kick":
                gesp.setdefault(t, []).append((an, g, name))
            elif t == "snare":
                gesp.setdefault(t, []).append((an, g, {"note": 37 if spur == "04_Rim" else 38}))
        for t in ("toms", "becken"):
            if sfs_gespielt and sfs_gespielt.get(t):
                gesp[t] = sfs_gespielt[t]
        if hh_ev:
            gesp["hihat"] = [(s_, d_, a_, 0.0 if a_ in ("halboffen", "offen_fuss_zu") else -99.0) for s_, d_, a_ in hh_ev]
        elif sfs_gespielt and sfs_gespielt.get("hihat"):
            gesp["hihat"] = sfs_gespielt["hihat"]
        try:
            bericht["midi"] = midi_aus_gespielt(eingabe, gesp, ziel, rimshot_note, midi_bpm)
        except Exception as e:  # noqa: BLE001
            info["midi_fehler"] = str(e)[:200]
        bericht["schlaege"] = {t: len(gesp.get(t, [])) for t in TEILE}
        return info
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _nur_hihat_stil(ziel, out, hh_wav, hh_ev, eingabe, sfs_gespielt, rimshot_note, midi_bpm, bericht):
    """2./3. Dez 2026: nur die Hi-Hat durch die Stil-Hi-Hat ersetzen (Kick/Snare/Toms/Becken aus der bewährten Kette),
    danach feste Studio-Mischung + Lautstärke-Kontrolle (studio_mischung.py). Summe = ganzes Schlagzeug."""
    import studio_mischung
    teil = {}
    for t in TEILE:
        y, _ = sf.read(os.path.join(ziel, f"{t}_neu.flac"), always_2d=True)
        teil[t] = y[:, :2].astype(np.float64)
    n = len(teil["kick"])
    h, sr_ = sf.read(hh_wav, always_2d=True)
    h = h[:n, :2].astype(np.float64)
    teil["hihat"] = np.pad(h, ((0, n - len(h)), (0, 0)))
    mix, fertig, bm = studio_mischung.aufnahme(teil, {t: t for t in TEILE})
    sf.write(out, mix.astype(np.float32), SR, subtype="PCM_24")
    for t, y in fertig.items():
        sf.write(os.path.join(ziel, f"{t}_neu.flac"), y.astype(np.float32), SR, subtype="PCM_24")
    gesp = dict(sfs_gespielt or {})
    gesp["hihat"] = [(s_, d_, a_, 0.0 if a_ in ("halboffen", "offen_fuss_zu") else -99.0) for s_, d_, a_ in hh_ev]
    try:
        bericht["midi"] = midi_aus_gespielt(eingabe, gesp, ziel, rimshot_note, midi_bpm)
    except Exception as e:  # noqa: BLE001
        bericht["midi_fehler"] = str(e)[:200]
    bericht["schlaege"] = dict(bericht.get("schlaege") or {}, hihat=len(hh_ev))
    return {"nur_hihat_stil": {"mischung": {g: v["geaendert_db"] for g, v in bm["mischung"].items()},
                               "kontrolle": bm["kontrolle"], "kontrolle_ok": bm["kontrolle_ok"]}}


def midi_aus_gespielt(eingabe, gespielt, ziel, rimshot_note=37, midi_bpm=120.0):
    """23. Nov 2026: MIDI aus genau den Schlägen, die „Schlag für Schlag“ spielt (Zeit = Einsatz der Aufnahme,
    Velocity aus der gespielten Lautstärke). Schreibt drums_neu.mid (ganzes Schlagzeug) und je Spur <teil>_neu.mid,
    alle mit denselben GM-Noten, demselben Tempo und derselben Zeitachse wie die Audio-Spuren."""
    alt = _gm_note_alt(ziel)
    def alt_note(t, erlaubt, sonst):
        k = [(abs(t - ta), n) for ta, n in alt if n in erlaubt and abs(t - ta) < 0.06]
        return min(k)[1] if k else sonst
    noten = {}
    for t_, lv, smp in gespielt.get("kick", []):
        noten.setdefault("kick", []).append((t_ / SR, 36, lv, "kick"))
    for t_, lv, smp in gespielt.get("snare", []):
        if isinstance(smp, dict) and smp.get("note"):          # 2. Dez 2026: KI-Plan sagt Rim (37) oder Snare (38)
            n_ = (rimshot_note or 37) if smp["note"] == 37 else 38
        else:
            n_ = alt_note(t_ / SR, {37, 40}, 38) if rimshot_note else 38
        noten.setdefault("snare", []).append((t_ / SR, n_, lv, "snare"))
    tom_hz = sorted({round(smp.get("tom_hz", 120)) for _, _, smp in gespielt.get("toms", [])})
    tn = {}
    for hz in tom_hz:                                   # tief -> hoch, jede Tom eigene Note, Reihenfolge bleibt
        n_ = _tom_note(hz)
        frei = [x for x in (41, 43, 45, 47, 48, 50) if x not in tn.values()]
        tn[hz] = n_ if n_ not in tn.values() else (min([x for x in frei if x > n_] or frei or [n_]))
    for t_, lv, smp in gespielt.get("toms", []):
        noten.setdefault("toms", []).append((t_ / SR, tn.get(round(smp.get("tom_hz", 120)), 47), lv, "toms"))
    for t_, lv, smp in gespielt.get("becken", []):
        noten.setdefault("becken", []).append((t_ / SR, alt_note(t_ / SR, {49, 51, 52, 55, 57, 59}, 49), lv, "becken"))
    # Hi-Hat (23. Nov 2026, Rise Up in Logic/SoCal geprüft, Fassung V3): je Stelle die Art ihres Hauptklangs –
    # zu = 42; betonte Stelle mit halb offen / offen = 46 (Open) + Fuß schließt (44 Foot Close, Velocity 70) nach 60 % des Abstands
    # zum nächsten Hi-Hat-Schlag; Fuß/Pedal = 44. Kein CC4 (Logic-Kits werten es nicht aus). Jeder Song bekommt so
    # seine eigene Hi-Hat, weil Stellen und Klänge aus seinem Hörmodell kommen.
    hh = sorted(gespielt.get("hihat", []), key=lambda x: x[0])
    for j, eintrag in enumerate(hh):
        t_, lv, name = eintrag[:3]
        nm = name.lower()
        betont = (eintrag[3] if len(eintrag) > 3 else 0.0) >= -6.0    # Stelle höchstens 6 dB unter der lautesten
        if "fuss" in nm or "pedale" in nm:
            noten.setdefault("hihat", []).append((t_ / SR, 44, lv, "hihat"))
        elif betont and ("halb" in nm or "auf-zu" in nm or "offen" in nm or "aperto" in nm):   # leise halb offen = zu
            noten.setdefault("hihat", []).append((t_ / SR, 46, lv, "hihat"))
            nx = hh[j + 1][0] if j + 1 < len(hh) else t_ + int(0.5 * SR)
            tz = t_ + int(0.6 * min(nx - t_, int(1.0 * SR)))
            noten.setdefault("hihat", []).append((tz / SR, 44, lv, "hihat", None, 70))
        else:
            noten.setdefault("hihat", []).append((t_ / SR, 42, lv, "hihat"))
    alle = sorted((x for v in noten.values() for x in v), key=lambda x: x[0])
    info = {"ganz": midi_schreiben(eingabe, alle, ziel, None, rimshot_note, midi_bpm)}
    namen = {"kick": "Kick", "snare": "Snare", "hihat": "Hi-Hat", "toms": "Toms", "becken": "Becken"}
    for teil, v in noten.items():
        info[teil] = midi_schreiben(eingabe, sorted(v, key=lambda x: x[0]), ziel, teil, rimshot_note, midi_bpm,
                                    name_datei=f"{teil}_neu", titel=f"Schlagzeug repariert – {namen.get(teil, teil)}")
    return info

def hh_hoeren(eingabe, ziel):
    """Hör-Modell (EfficientAT, wie die Instrumenten-Erkennung) hört die GANZE Schlagzeugspur ab: wie sicher klingt
    alle 0,5 s eine Hi-Hat? Gemeinsames Hör-Modul aller Reparaturen (hoer_tor.py) – jede Spur wird pro Song nur einmal
    abgehört. Rückgabe (t, wert) oder None, wenn das Modell hier nicht verfügbar ist."""
    try:
        d_ = os.path.dirname(HIER)
        if d_ not in sys.path:
            sys.path.insert(0, d_)
        import hoer_tor as ht
        return ht.verlauf(d.lade(eingabe), SR, "hihat")
    except Exception:  # noqa: BLE001
        return None


def hihat_ergaenzen(eingabe, teile_dir, hits, bericht, ziel):
    """14. Nov 2026: Hi-Hat-Schläge, die die Trennung (Hi-Hat-Teilspur) verloren hat, aus der GANZEN Schlagzeugspur
    ergänzen – für jede Schlagzeugspur gleich. Ein fehlender Schlag wird nur gespielt, wenn
      1. die ganze Spur dort in den Höhen einen Anschlag hat, den Snare/Becken/Kick/Toms nicht erklären,
      2. er klingt wie die Hi-Hat dieses Songs (Höhen gegen Mitten, schnelles Abklingen wie die echten HH-Schläge),
      3. er ins Muster passt (ein Takt davor/danach liegt dort auch ein HH-Schlag) ODER das Hör-Modell an dieser
         Stelle deutlich eine Hi-Hat hört.
    Lautstärke wie die Hi-Hat-Schläge daneben (gemessen an der ganzen Spur)."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    from scipy.ndimage import uniform_filter1d
    if len(hits) < 8:
        return hits
    melde("… höre die ganze Schlagzeugspur nach fehlenden Hi-Hat-Schlägen ab (Hör-Modell)")
    voll = d.lade(eingabe)
    hp = butter(4, 7000, "high", fs=SR, output="sos")
    M = sosfiltfilt(hp, voll.mean(1))
    mid = sosfiltfilt(butter(4, [1000, 5000], "band", fs=SR, output="sos"), voll.mean(1))
    O = [sosfiltfilt(hp, d.lade(os.path.join(teile_dir, f"{t}.flac")).mean(1)) for t in ("snare", "becken", "kick", "toms")]
    w = int(0.03 * SR)

    def P(q, a, x0=0.0, x1=0.03):
        z = q[a + int(x0 * SR):a + int(x1 * SR)]
        return float(np.mean(z ** 2)) + 1e-14 if len(z) else 1e-14

    def rest(a):
        return 10 * np.log10(max(P(M, a) - sum(P(q, a) for q in O), 1e-14))

    def merk(a):
        return (10 * np.log10(P(M, a, 0, .04) / P(mid, a, 0, .04)), 10 * np.log10(P(M, a, 0, .04) / P(M, a, .08, .14)))
    ht = np.array(sorted(h.get("einsatz", h["start"]) for h in hits))
    F = np.array([merk(int(a)) for a in ht if a + int(0.14 * SR) < len(M)])
    r_min, a_min = np.nanpercentile(F[:, 0], 20), np.nanpercentile(F[:, 1], 20)
    R = np.array([rest(int(a)) for a in ht])
    ref_r = float(np.median(R))
    pg = np.array([h["pegel"] for h in hits])
    tempo, _ = librosa.beat.beat_track(y=voll.mean(1).astype(np.float32), sr=SR, hop_length=512)
    takt = int(4 * 60 / max(float(np.atleast_1d(tempo)[0]), 40) * SR)
    hoer = hh_hoeren(eingabe, ziel)
    if hoer is not None:
        ht_t, hv = hoer[0], uniform_filter1d(hoer[1], 5)
        hoer_grenze = max(0.10, float(np.percentile(hv, 75)))
    env = librosa.onset.onset_strength(y=M.astype(np.float32), sr=SR, hop_length=256)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=256, units="samples", backtrack=True,
                                    delta=0.07)
    neu, wegen = [], {"muster": 0, "hoer_modell": 0}
    for a in on:
        a = int(a)
        if a + int(0.14 * SR) >= len(M) or np.min(np.abs(ht - a)) < 0.03 * SR:
            continue
        r_ = rest(a)
        if r_ < ref_r - 10 or r_ < 10 * np.log10(sum(P(q, a) for q in O)):
            continue
        hm, ab = merk(a)
        gehoert = hoer is not None and float(np.interp(a / SR, ht_t, hv)) >= hoer_grenze
        # hört das Hör-Modell hier eine Hi-Hat, darf der Klang etwas weiter weg liegen (z. B. leiser gespielte Hi-Hat)
        streng = ab >= a_min and hm >= r_min
        locker = ab >= a_min - 6 and hm >= r_min - 7
        muster = streng and any(np.min(np.abs(ht - (a + k * takt))) < 0.03 * SR for k in (-2, -1, 1, 2))
        if not (muster or (gehoert and locker)):
            if os.environ.get("HH_DEBUG") and a / SR < 10:
                melde(f"  HH-Debug {a / SR:.2f} rest {r_:.1f}/{ref_r:.1f} klang {hm:.1f}/{r_min:.1f} ab {ab:.1f}/{a_min:.1f} hoer {gehoert}")
            continue
        p_ = float(np.clip(np.median(pg) + (r_ - ref_r), pg.min(), np.percentile(pg, 90)))
        neu.append({"start": a, "einsatz": a, "spitze": a, "pegel": p_, "art": "hh_zu", "ergaenzt": True,
                    "ausklang": 0.1, "_grund": "muster" if muster else "hoer_modell"})
    # nur vom Hör-Modell bestätigte Schläge zusätzlich nur, wenn sie in einer gleichmäßigen Reihe stehen
    # (mind. 4 Schläge im gleichen Abstand, wie eine gespielte Hi-Hat) – einzelne Höhen-Reste bleiben draußen
    alle = np.array(sorted(list(ht) + [h["start"] for h in neu]))

    def in_reihe(a):
        i = int(np.searchsorted(alle, a))
        for lo in range(max(0, i - 3), i + 1):
            seg = alle[lo:lo + 4]
            if len(seg) == 4 and seg[0] <= a <= seg[-1]:
                dd = np.diff(seg)
                if dd.min() > 0.07 * SR and dd.max() < 1.2 * dd.min() + 0.01 * SR:
                    return True
        return False
    neu = [h for h in neu if h["_grund"] == "muster" or in_reihe(h["start"])]
    for h in neu:
        wegen[h.pop("_grund")] += 1
    bericht["hihat_ergaenzt"] = {"schlaege": len(neu), "grund": wegen, "hoer_modell": hoer is not None,
                                 "zeiten": [round(h["start"] / SR, 2) for h in neu][:60]}
    if neu:
        melde(f"✔ {len(neu)} Hi-Hat-Schläge ergänzt, die beim Trennen verloren gingen")
    return sorted(hits + neu, key=lambda h: h["start"])


def hihat_lautstaerke(eingabe, teile_dir, x, hits, hh_ref, bericht):
    """Trennverlust ausgleichen (echte HH-Höhen = Gesamtspur minus alle anderen Teile) und
    gleichmäßige Grundlautstärke wie an der Bezugsstelle; wirklich leise Schläge bleiben leise,
    reines Übersprechen wird nicht gespielt."""
    from scipy.signal import butter, sosfiltfilt
    hp6 = butter(4, 6000, "high", fs=SR, output="sos")
    hf = lambda z: sosfiltfilt(hp6, z.mean(1))  # noqa: E731
    M = hf(d.lade(eingabe))
    andere = [hf(d.lade(os.path.join(teile_dir, f"{t}.flac"))) for t in ("kick", "snare", "toms", "becken")]
    H = hf(x)
    w = int(0.03 * SR)
    verlust = np.zeros(len(hits))
    rest_db = np.zeros(len(hits))
    for i, h in enumerate(hits):
        a0 = h["start"]
        P = lambda q: float(np.mean(q[a0:a0 + w] ** 2)) + 1e-14  # noqa: E731
        rest = max(P(M) - sum(P(q) for q in andere), 1e-14)
        verlust[i] = float(np.clip(10 * np.log10(rest / P(H)), 0, 12))
        rest_db[i] = 10 * np.log10(rest)
    t = np.array([h["start"] / SR for h in hits])
    p0 = np.array([h["pegel"] for h in hits])
    p = p0 + verlust
    a_s, b_s = hh_ref if hh_ref else hh_ref_automatisch(t, rest_db)
    imref = (t >= a_s - 2) & (t < b_s + 2)
    if imref.sum() < 3:
        imref = np.ones(len(t), bool)
    ref = float(np.median(p[imref]))
    ref_h = float(np.median(rest_db[imref]))
    aktiv = rest_db > ref_h - 10
    leise = (~aktiv) & (rest_db > ref_h - 20)
    lokal = np.array([np.median(p[aktiv & (np.abs(t - ti) <= 4.0)]) if np.any(aktiv & (np.abs(t - ti) <= 4.0)) else ref
                      for ti in t])
    abw = p - lokal
    k = imref & aktiv
    hi = np.percentile(abw[k], 95) if k.any() else 6.0
    neu = np.where(aktiv, ref + np.minimum(abw, hi + 1), ref + (rest_db - ref_h))
    for h, q in zip(hits, neu):
        h["pegel"] = float(q)
    bleib = aktiv | leise
    bericht["hihat_lautstaerke"] = {"bezug_s": [round(a_s, 1), round(b_s, 1)], "bezug_automatisch": hh_ref is None,
                                    "trennverlust_db_median": round(float(np.median(verlust)), 1),
                                    "leise_gespielt": int(leise.sum()), "nicht_gespielt": int((~bleib).sum())}
    return [h for h, b in zip(hits, bleib) if b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eingabe")
    ap.add_argument("ziel")
    ap.add_argument("--hh-ref", default=None)
    ap.add_argument("--fremd-trommel", action="store_true")
    ap.add_argument("--vergleich", action="store_true",
                    help="Original-Teilspuren (MP3) + vergleich.html zum Gegenhören mit ablegen (kostet Abholzeit)")
    ap.add_argument("--teile-ordner", default=None)
    ap.add_argument("--weg-json", default=None)
    ap.add_argument("--nur", choices=list(TEILE), default=None,
                    help="nur dieses Element reparieren (Eingabe z. B. ein Kick-Stem)")
    ap.add_argument("--rimshot-note", type=int, choices=(37, 40), default=37,
                    help="MIDI-Note für Rimshot: 37 = GM Side Stick, 40 = echter Rimshot")
    ap.add_argument("--timing-korrigieren", action="store_true",
                    help="Timing-Wackeln entfernen (Raster aus der Spur selbst, ohne Bezugsspur)")
    ap.add_argument("--midi-bpm", type=float, default=120.0,
                    help="Tempo der MIDI-Datei (Standard 120 = neues Logic-Projekt; echtes Song-Tempo für richtiges Raster)")
    ap.add_argument("--modelle", default=os.path.expanduser("~/HELTECH_Stems/models/"))
    ap.add_argument("--song", default=None, help="ganzer Song (22. Nov 2026: Hi-Hat-Hörmodell, Becken-Pause)")
    ap.add_argument("--ohne-schlag-fuer-schlag", action="store_true", help="nur Stand G (Rückweg)")
    ap.add_argument("--ohne-saeubern", action="store_true", help="Stem nicht auf Hand-Trommeln säubern (Rückweg)")
    ap.add_argument("--ki-plan", default=None, help="ki_plan.json (2. Dez 2026: ADTOF + CLAP) → Kick/Rim/Snare aus KI-Plan, Hi-Hat nach Stil")
    for _t in ("toms", "snare", "congas", "percussion", "hh", "tambourine"):  # 18./19. Nov: 53er-Spuren; 25. Nov: Tamburin (Hi-Hat)
        ap.add_argument(f"--s53-{_t}", default=None)
    a = ap.parse_args()
    os.makedirs(a.ziel, exist_ok=True)
    try:
        if a.teile_ordner:
            teile_dir = a.teile_ordner
        else:
            melde("… trenne Schlagzeug in Kick/Snare/Toms/Hi-Hat/Becken (dauert einige Minuten)")
            teile_dir = trennen(a.eingabe, a.ziel, a.modelle)
        # 2. Dez 2026: KI-Plan (ADTOF + CLAP) – hier im Schlagzeug-Schritt, damit er auf dem Mac UND auf RunPod für
        # alle Nutzer gleich läuft (Modelle: Mac-Umgebungen bzw. Image/Volume). Fehlen sie, bleibt die bewährte Kette.
        if not a.ki_plan and not a.nur and os.environ.get("HIELTECH_KI_PLAN", "").strip().lower() != "aus":
            try:
                import ki_plan as _kp
                a.ki_plan = _kp.machen(a.eingabe, a.song, os.path.join(a.ziel, "ki"), melde=melde)
                if a.ki_plan:
                    os.environ["HIELTECH_KI_PLAN_JSON"] = a.ki_plan     # 3. Dez 2026: Becken nur, wo die KI eins hört
            except Exception as e:  # noqa: BLE001
                melde(f"… KI-Plan übersprungen ({str(e)[:150]})")
        trommel_info = {}
        s53 = {t: getattr(a, f"s53_{t}") for t in ("toms", "snare", "congas", "percussion", "hh", "tambourine")}
        # 4. Dez 2026: 53er-Spuren auch für die Hi-Hat nach Stil (Tamburin/Hand-Trommeln erkennen, hh_stil.py)
        os.environ["HIELTECH_S53_JSON"] = json.dumps({k: v for k, v in s53.items() if v and os.path.isfile(v)})
        # 28. Nov 2026 (Money Tumble Down, „gut, bauen“): spielen Hand-Trommeln (Congas/Djembe) laut und oft mit, wird
        # der Schlagzeug-Stem erst gesäubert (Djembe-Bass als zweite Kick, Trommel-Reste als Snare/Toms) und dann noch
        # einmal in Kick/Snare/… getrennt. Ohne Hand-Trommeln bleibt alles wie vorher.
        saeubern_info = None
        if not a.nur and s53.get("congas") and not a.ohne_saeubern:
            try:
                import stem_saeubern
                melde("… prüfe auf Hand-Trommeln (Congas/Djembe) im Schlagzeug")
                sauber = os.path.join(a.ziel, "schlagzeug_gesaeubert.wav")
                saeubern_info = stem_saeubern.saeubern(a.eingabe, teile_dir, s53, sauber)
                if saeubern_info.get("gesaeubert"):
                    melde(f"✔ Hand-Trommeln gefunden ({saeubern_info['hand_trommeln']['laute_einsaetze_je_min']} je Minute) – "
                          f"Schlagzeug gesäubert ({saeubern_info.get('tiefe_reste_weg', 0)} tiefe Trommel-Schläge raus), trenne neu")
                    teile_dir = trennen(sauber, os.path.join(a.ziel, "gesaeubert"), a.modelle)
                    a.eingabe = sauber
                elif saeubern_info.get("grund"):
                    melde(f"✔ {saeubern_info['grund']} – Schlagzeug bleibt wie getrennt")
                else:
                    melde("✔ keine Hand-Trommeln – Schlagzeug bleibt wie getrennt")
            except Exception as e:  # noqa: BLE001 – nie an diesem Zusatzschritt scheitern
                import traceback
                traceback.print_exc()
                saeubern_info = {"fehler": str(e)[:300]}
                melde(f"… Säubern übersprungen ({str(e)[:150]})")
        teile_roh_sfs = teile_dir                    # 22. Nov 2026: Original-Trennung (vor Trommel-Abzug) für Schlag für Schlag
        if not a.nur and (s53["congas"] or s53["percussion"]):
            melde("… ziehe Trommeln (Congas/Percussion, 53er-Modell) aus Toms und Snare ab")
            try:
                roh_teile = teile_dir
                teile_dir = trommeln_abziehen(teile_dir, a.ziel, s53, trommel_info)
                t_ = trommel_info.get("trommeln_abgezogen", {})
                melde("✔ Trommeln abgezogen – " + ", ".join(
                    f"{k}: {v['entfernt_prozent']} % Klang entfernt" for k, v in t_.items() if isinstance(v, dict)))
                # 18. Nov 2026 (Mehr-Song-Test): das 53er hört die echte Snare oft als „Percussion“ – die Haupt-Snare
                # des Songs (regelmäßig auf dem Backbeat, eigener Klang) wird nie entfernt, sondern zurückgeholt
                # 20. Nov 2026: AUS – kam erst nach dem Rise-Up-Hörtest 5b (18. Nov) dazu und holte dort Schläge zurück,
                # die nicht in die Snare gehören. Stand = genau wie 5b. (snare_schutz.py bleibt liegen, wird nicht benutzt)
                if False and teile_dir != roh_teile and os.path.exists(os.path.join(roh_teile, "snare.flac")):
                    try:
                        import snare_schutz
                        sch = snare_schutz.wiederherstellen(os.path.join(roh_teile, "snare.flac"),
                                                            os.path.join(teile_dir, "snare.flac"), a.eingabe)
                        trommel_info.setdefault("trommeln_abgezogen", {})["snare_schutz"] = sch
                        melde(f"✔ Haupt-Snare geschützt ({sch['haupt_snare_geschuetzt']} Schläge, "
                              f"{sch['zurueckgeholt']} zurückgeholt)")
                    except Exception as e:  # noqa: BLE001
                        melde(f"… Haupt-Snare-Schutz übersprungen ({str(e)[:150]})")
            except Exception as e:  # noqa: BLE001 – nie an diesem Zusatzschritt scheitern
                melde(f"… Trommeln abziehen übersprungen ({str(e)[:150]})")
                trommel_info = {"trommeln_abgezogen": {"fehler": str(e)[:200]}}
        weg = json.load(open(a.weg_json)) if a.weg_json else None
        info_fremd = None
        if a.fremd_trommel and not weg:
            melde("… suche gestimmte Fremd-Trommel")
            weg, info_fremd = fremd_trommel_finden(teile_dir)
        hh_ref = tuple(float(v) for v in a.hh_ref.split(",")) if a.hh_ref else None
        # 23. Nov 2026: mit „Schlag für Schlag“ macht dieser Schritt die Timing-Korrektur selbst (Gefühl bleibt) – die alte
        # 16tel-Korrektur von Stand G gilt nur noch ohne ihn (Rückweg oder einzelnes Teil)
        g_timing = a.timing_korrigieren and (a.ohne_schlag_fuer_schlag or bool(a.nur))
        out, bericht = neu_spielen(a.eingabe, teile_dir, a.ziel, hh_ref, weg, a.nur, a.rimshot_note, a.midi_bpm, g_timing,
                                   vergleich=a.vergleich)
        if info_fremd:
            bericht["fremd_trommel"] = info_fremd
        if saeubern_info is not None:
            bericht["saeubern"] = saeubern_info
        if not a.nur:                              # 19. Nov 2026: Feinschliff fürs ganze Schlagzeug
            try:
                import drum_feinschliff as fs
                neu, fb = fs.feinschliff(a.eingabe, teile_dir, a.ziel, s53.get("snare"), s53.get("hh"), melde=melde)
                # 22. Nov 2026: Schlag für Schlag + Hi-Hat-Hörmodell (Rise Up Test 8). Bei Fehler bleibt Stand G.
                if not a.ohne_schlag_fuer_schlag:
                    try:
                        import schlag_fuer_schlag as sfs

                        def _hh_trennen(mix):
                            import tempfile
                            import shutil as _sh
                            td = tempfile.mkdtemp(prefix="sfs_pruef_")
                            try:
                                p_ = os.path.join(td, "ausschnitt.wav")
                                sf.write(p_, mix, SR, subtype="PCM_24")
                                td_ = trennen(p_, td, a.modelle)
                                return sfs._mono(os.path.join(td_, "hihat.flac"))
                            finally:
                                _sh.rmtree(td, ignore_errors=True)
                        neu2, sb = sfs.ausfuehren(neu, teile_roh_sfs, s53, a.song, a.eingabe, bericht, fb, kr.SAMPLES,
                                                  trennen_fn=_hh_trennen, melde=melde, timing=a.timing_korrigieren)
                        neu = neu2
                        gespielt = sb.pop("_gespielt", None)
                        sfs_gespielt = gespielt
                        bericht["schlag_fuer_schlag"] = sb
                        if gespielt:                      # 23. Nov 2026: MIDI genau aus dem, was klingt (+ je Spur)
                            try:
                                bericht["midi"] = midi_aus_gespielt(a.eingabe, gespielt, a.ziel, a.rimshot_note, a.midi_bpm)
                            except Exception as e_:  # noqa: BLE001 – dann bleibt das MIDI von Stand G
                                bericht["midi_sfs_fehler"] = str(e_)[:200]
                        melde("✔ Schlag für Schlag fertig (eigene Bibliothek, Hi-Hat-Hörmodell)")
                    except Exception as e:  # noqa: BLE001 – dann bleibt Stand G
                        import traceback
                        traceback.print_exc()
                        bericht["schlag_fuer_schlag"] = {"fehler": str(e)[:300]}
                        melde(f"… Schlag für Schlag übersprungen – Stand G bleibt ({str(e)[:150]})")
                n_ = min(len(y) for y in neu.values())
                # 20. Nov 2026: wie am 18. Nov (Rise-Up-Hörtest 5b) – ganze Spur auf die Spitze angepasst, KEIN Begrenzer
                mix = sum(y[:n_, :2] for y in neu.values())
                # 28. Nov 2026 (probe.mp3, Inhaber): die Spuren sind schon so laut wie im Original (Schlag für Schlag,
                # Pegel-Selbstprüfung) – nur noch leiser, wenn eine Spitze über 0,98 käme (vorher immer auf 0,98 hoch)
                faktor = 0.98 / (np.abs(mix).max() + 1e-9)
                if isinstance(bericht.get("schlag_fuer_schlag"), dict) and bericht["schlag_fuer_schlag"].get("pegel_wie_original") \
                        and "fehler" not in bericht["schlag_fuer_schlag"]["pegel_wie_original"]:
                    faktor = min(1.0, faktor)
                mix = mix * faktor
                sf.write(out, mix, SR, subtype="PCM_24")
                # 23. Nov 2026: Einzelspuren mit DEMSELBEN Faktor wie das ganze Schlagzeug und ohne Abschneiden –
                # alle Spuren zusammen im Programm = 1:1 das ganze Schlagzeug (vorher +1,7 dB und Kick/Snare gekappt)
                for t, y in neu.items():
                    sf.write(os.path.join(a.ziel, f"{t}_neu.flac"), (y[:n_, :2] * faktor).astype(np.float32), SR, subtype="PCM_24")
                bericht["einzelspuren_faktor_db"] = round(float(20 * np.log10(faktor)), 2)
                bericht["feinschliff"] = fb
                melde("✔ Feinschliff fertig (Hi-Hat-Muster, Snare, Kick, Toms, Becken)")
            except Exception as e:  # noqa: BLE001 – dann bleibt die bisherige Reparatur
                import traceback
                traceback.print_exc()
                bericht["feinschliff"] = {"fehler": str(e)[:300]}
                melde(f"… Feinschliff übersprungen – bisherige Reparatur bleibt ({str(e)[:150]})")
        # 2. Dez 2026 (Inhaber, „baue mir den kompletten Plan“): die bewährte Kette oben bleibt unverändert (53er,
        # Säubern, Schlag für Schlag, Hörmodell, Becken, Toms). Danach – nur mit KI-Plan – ersetzt die KI Kick und
        # Rim/Snare, die Hi-Hat kommt aus den 24 eigenen Stilen (hh_stil.py), Becken und Toms bleiben wie oben.
        # Lautheit wie der ganze Song. Bei jedem Fehler bleibt das Ergebnis der bewährten Kette.
        if a.ki_plan and os.path.isfile(a.ki_plan) and not a.nur and isinstance(bericht.get("feinschliff"), dict) \
                and "fehler" not in bericht["feinschliff"]:
            try:
                melde("… KI-Plan: Kick und Rim/Snare aus der KI, Hi-Hat nach Stil, Becken/Toms wie bisher")
                bericht["ki_kombi"] = ki_kombi(a.eingabe, teile_roh_sfs, a.ki_plan, a.song, a.ziel, out,
                                               locals().get("sfs_gespielt"), a.rimshot_note, a.midi_bpm, bericht)
                melde("✔ KI-Plan fertig (Hi-Hat-Stil: " + ", ".join(bericht["ki_kombi"].get("hihat_stile", ["bisher"])) + ")")
            except Exception as e:  # noqa: BLE001 – dann bleibt die bewährte Kette
                import traceback
                traceback.print_exc()
                bericht["ki_kombi"] = {"fehler": str(e)[:300]}
                melde(f"… KI-Plan übersprungen – Schlagzeug wie bisher ({str(e)[:150]})")
        if os.path.normpath(str(teile_dir)) == os.path.normpath(os.path.join(a.ziel, "teile_ohne_trommeln")):  # nur selbst erzeugte Zwischen-Teile löschen
            import shutil
            shutil.rmtree(teile_dir, ignore_errors=True)
        if trommel_info or "feinschliff" in bericht or "ki_kombi" in bericht:
            bericht.update(trommel_info)
            try:                                   # Bericht mit den neuen Einträgen erneut schreiben
                json.dump(bericht, open(os.path.join(a.ziel, "bericht.json"), "w"), indent=1, ensure_ascii=False)
            except OSError:
                pass
        print(json.dumps({"ok": True, "datei": out, "ordner": a.ziel,
                          "schlaege": bericht.get("schlaege"), "hihat": bericht.get("hihat_lautstaerke")},
                         ensure_ascii=False))
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            import time                                   # 24. Nov 2026: ganzer Fehlerweg zum Nachlesen (Oberfläche zeigt nur das Ende)
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "letzter_fehler.txt"), "w", encoding="utf-8") as f_:
                f_.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + " ".join(sys.argv) + "\n\n" + traceback.format_exc())
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps({"ok": False, "fehler": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
