# -*- coding: utf-8 -*-
"""ki_plan.py – KI-Plan fürs Schlagzeug (2. Dez 2026, „gut, bauen“).
Zwei fertig trainierte Modelle hören, WAS im Song gespielt wird – kein eigenes Training:
  • ADTOF (Zehren et al., auf echte Schlagzeug-Aufnahmen trainiert): Kick/Snare/Hi-Hat/Toms/Becken Schlag für Schlag,
    einmal in der getrennten Schlagzeugspur und einmal im ganzen Song (die Trennung verliert Snare/Hi-Hat-Schläge).
  • CLAP (LAION, schon in der App): Wächter Toms gegen Handtrommeln (Conga/Djembe/Bongo/Nyabinghi).
Läuft auf dem Mac (eigene Umgebungen heltech_stems_adtof / heltech_stems_detect). Ergebnis: ki_plan.json, das
kit_paket.py (Mac oder GPU) liest. Fehlt ein Modell, gibt machen() None zurück → App rechnet wie vorher.

Aufrufe innerhalb der Modell-Umgebungen (macht machen() selbst):
  python ki_plan.py --wav QUELLE ZIEL.wav               (beliebiges Format → WAV mono 44,1 kHz)
  python ki_plan.py --adtof-json STEM.mid [SONG.mid] OUT.json
  python ki_plan.py --clap SPUR.wav OUT.json
"""
import json
import os
import subprocess
import sys

H = os.path.expanduser("~/HELTECH_Stems")
HIER = os.path.dirname(os.path.abspath(__file__))


def _erstes(*wege):
    for w in wege:
        if w and os.path.isfile(w):
            return w
    return None


# Mac (eigene Conda-Umgebungen) oder RunPod (Umgebungen im Image, siehe Dockerfile.runpod) – derselbe Code
ADTOF_PY = _erstes(os.environ.get("HIELTECH_ADTOF_PY"), "/opt/hieltech_adtof_venv/bin/python",
                   os.path.expanduser("~/miniforge3/envs/heltech_stems_adtof/bin/python"))
CLAP_PY = _erstes(os.environ.get("HIELTECH_CLAP_PY"), "/opt/hieltech_clap_venv/bin/python",
                  os.path.expanduser("~/miniforge3/envs/heltech_stems_detect/bin/python"))
ADTOF_SKRIPT = _erstes(os.path.join(HIER, "get_drums_midi_adtof_step.py"), os.path.join(H, "get_drums_midi_adtof_step.py"))
CLAP_NAME = "music_audioset_epoch_15_esc_90.14.pt"
CLAP_URL = "https://huggingface.co/lukewys/laion_clap/resolve/main/" + CLAP_NAME
CLAP_CKPT = _erstes(os.path.join(H, "clap_models", CLAP_NAME), os.path.join("/runpod-volume/hieltech_modelle/clap", CLAP_NAME))
CLAP_VOLUME = "/runpod-volume/hieltech_modelle/clap"


def _clap_ckpt():
    """CLAP-Gewichte (CC0, 2,35 GB): Mac = eigener Ordner; RunPod = einmal aufs Volume laden, danach liegen sie dort."""
    global CLAP_CKPT
    if CLAP_CKPT:
        return CLAP_CKPT
    if not os.path.isdir("/runpod-volume"):
        return None
    os.makedirs(CLAP_VOLUME, exist_ok=True)
    ziel = os.path.join(CLAP_VOLUME, CLAP_NAME); tmp = ziel + ".teil"
    r = subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "10", "-o", tmp, CLAP_URL], capture_output=True, timeout=1800)
    if r.returncode == 0 and os.path.getsize(tmp) > 2e9:
        os.replace(tmp, ziel); CLAP_CKPT = ziel
    return CLAP_CKPT


ART = {35: "kick", 36: "kick", 38: "snare", 37: "snare", 40: "snare", 42: "hihat", 44: "hihat", 46: "hihat",
       41: "toms", 43: "toms", 45: "toms", 47: "toms", 48: "toms", 50: "toms", 49: "becken", 51: "becken",
       52: "becken", 55: "becken", 57: "becken", 59: "becken"}
CLAP_TEXTE = {"Toms": ["tom-tom drums", "a drum fill on toms"],
              "Conga": ["conga drums", "congas played by hand"], "Bongo": ["bongo drums"],
              "Djembe": ["a djembe", "african hand drum"], "Nyabinghi": ["nyabinghi drums", "rasta hand drums"]}


def _wav(quelle, ziel):
    import librosa
    import soundfile as sf
    y, _ = librosa.load(quelle, sr=44100, mono=True)
    sf.write(ziel, y, 44100, subtype="PCM_16")


def _adtof_json(mids, out):
    import pretty_midi
    d = {k: [] for k in ("kick", "snare", "hihat", "toms", "becken")}
    for m in mids:
        for ins in pretty_midi.PrettyMIDI(m).instruments:
            for n in ins.notes:
                if n.pitch in ART:
                    d[ART[n.pitch]].append(round(float(n.start), 4))
    json.dump({k: sorted(v) for k, v in d.items()}, open(out, "w"))


def _clap(wav, out, ckpt=None):
    import numpy as np
    import librosa
    import laion_clap
    m = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    m.load_ckpt(ckpt or CLAP_CKPT, verbose=False)
    T = {}
    for k, s in CLAP_TEXTE.items():
        e = m.get_text_embedding(s, use_tensor=False)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        v = e.mean(0)
        T[k] = v / np.linalg.norm(v)
    y, _ = librosa.load(wav, sr=48000, mono=True)
    n, h = 3 * 48000, 48000
    st = list(range(0, max(1, len(y) - n + 1), h))
    A = []
    for i in range(0, len(st), 16):
        A.append(m.get_audio_embedding_from_data([y[s:s + n] for s in st[i:i + 16]], use_tensor=False))
    A = np.concatenate(A)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    S = {k: (A @ v).tolist() for k, v in T.items()}
    hand = np.max([S[k] for k in ("Conga", "Bongo", "Djembe", "Nyabinghi")], 0)
    json.dump({"t": [s / 48000 + 1.5 for s in st], "toms": S["Toms"], "hand": hand.tolist()}, open(out, "w"))


def _lauf(cmd, melde, was, zeit=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=zeit)
    if r.returncode != 0:
        raise RuntimeError(f"{was}: {(r.stderr or r.stdout)[-300:]}")
    return r


def machen(drums_wav, song=None, ziel=None, melde=print):
    """ADTOF (Spur + ganzer Song) und CLAP laufen lassen → Pfad zu ki_plan.json, sonst None (App rechnet wie vorher)."""
    import tempfile
    if not (ADTOF_PY and ADTOF_SKRIPT):
        melde("… KI-Plan übersprungen (ADTOF-Umgebung fehlt)")
        return None
    ziel = ziel or tempfile.mkdtemp(prefix="ki_plan_")
    os.makedirs(ziel, exist_ok=True)
    hier = os.path.abspath(__file__)
    try:
        melde("… KI hört das Schlagzeug ab (ADTOF: Kick, Snare, Hi-Hat, Toms, Becken)")
        stem = os.path.join(ziel, "ki_stem.wav")
        _lauf([ADTOF_PY, hier, "--wav", drums_wav, stem], melde, "Umwandeln")
        mids = [os.path.join(ziel, "ki_stem.mid")]
        _lauf([ADTOF_PY, ADTOF_SKRIPT, stem, mids[0]], melde, "ADTOF Spur")
        if song and os.path.isfile(song):
            melde("… KI hört den ganzen Song ab (findet Schläge, die die Trennung verloren hat)")
            sw = os.path.join(ziel, "ki_song.wav")
            _lauf([ADTOF_PY, hier, "--wav", song, sw], melde, "Umwandeln Song")
            mids.append(os.path.join(ziel, "ki_song.mid"))
            _lauf([ADTOF_PY, ADTOF_SKRIPT, sw, mids[1]], melde, "ADTOF Song")
        aj = os.path.join(ziel, "ki_adtof.json")
        _lauf([ADTOF_PY, hier, "--adtof-json", *mids, aj], melde, "ADTOF lesen")
        plan = {"adtof": json.load(open(aj)), "clap": None}
        ck = _clap_ckpt() if CLAP_PY else None
        if CLAP_PY and ck:
            melde("… KI prüft Toms gegen Handtrommeln (CLAP)")
            cj = os.path.join(ziel, "ki_clap.json")
            try:
                _lauf([CLAP_PY, hier, "--clap", stem, cj, ck], melde, "CLAP")
                plan["clap"] = json.load(open(cj))
            except Exception as e:  # noqa: BLE001 – ohne Wächter: Toms nur nach ADTOF
                melde(f"… CLAP übersprungen ({str(e)[:120]})")
        out = os.path.join(ziel, "ki_plan.json")
        json.dump(plan, open(out, "w"))
        a = plan["adtof"]
        melde("✔ KI-Plan: " + ", ".join(f"{k} {len(v)}" for k, v in a.items())
              + (" | Toms/Trommeln geprüft" if plan["clap"] else ""))
        return out
    except Exception as e:  # noqa: BLE001 – nie an der KI scheitern
        melde(f"… KI-Plan übersprungen ({str(e)[:150]})")
        return None


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--wav":
        _wav(a[1], a[2])
    elif a and a[0] == "--adtof-json":
        _adtof_json(a[1:-1], a[-1])
    elif a and a[0] == "--clap":
        _clap(a[1], a[2], a[3] if len(a) > 3 else None)
    elif len(a) >= 1:
        print(machen(a[0], a[1] if len(a) > 1 else None, a[2] if len(a) > 2 else None))
