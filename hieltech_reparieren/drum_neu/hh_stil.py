# -*- coding: utf-8 -*-
"""hh_stil.py – Hi-Hat nach Stil (2. Dez 2026, Inhaber).
Die App hört, welcher der 24 eigenen Hi-Hat-Stile (AI_ Acoustic Drums/Hi-Hat/6_Stile, HiHat_Stile_Muster.json) in
jedem Takt gespielt wird, nimmt für den Song die 1–3 Stile, die wirklich vorkommen, und spielt sie durchgehend mit den
eigenen Hi-Hat-Klängen. Aufgehört wird nur dort, wo im Original wirklich keine Hi-Hat ist (mindestens ein Takt ohne
Hi-Hat in Trennung UND KI). Timing: Raster des Songs, jeder Schlag rastet auf einen echten Original-Anschlag ein,
wenn einer in der Nähe liegt.
3. Dez 2026 (Inhaber, Hörtest Lion Vibration „sehr gut“): Stil wird nach den SCHLÄGEN erkannt (Lage + Betonung,
gemessen im ganzen Schlagzeug), nicht nach dem Klang der getrennten KI-Spur; tempo-unabhängig (halbes/normales/
doppeltes Raster, Vorschlag in ms); Lage jedes Schlags vom Schlagzeuger, Klang + Betonung aus dem Stil; Hi-Hat spielt
durch – Stopp nur im Fill, bei Song-Stille und für den einen Schlag auf einem Becken. Einstieg: ausfuehren_d().
Aufruf: hh_stil.py SCHLAGZEUG.wav TEILE_ORDNER KI_PLAN.json KIT_ORDNER ZIEL.wav [BERICHT.json]"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import librosa

SR = 44100
SLOTS = 12                                   # je Viertel: 16tel (0,3,6,9) und Triolen (0,4,8)
KLAENGE = {
    'zu': ['HiHat_zu_leise_140ms_Nr0426-195.wav', 'HiHat_zu_leise_150ms_Nr0426-145.wav', 'HiHat_zu_leise_110ms_Nr0426-143.370.wav'],
    'zu_mittel': ['HiHat_zu_mittel_150ms_Nr0426-203.1.wav', 'HiHat_zu_mittel_180ms_Nr0426-191.1.wav'],
    'zu_leise': ['HiHat_zu_leise_110ms_Nr0426-143.371.wav', 'HiHat_zu_leise_170ms_Nr0426-147.188.wav'],
    'halboffen': ['HiHat_halboffen_mittel_280ms_Nr0426-201.1.wav', 'HiHat_halboffen_mittel_310ms_Nr0426-223.1.wav'],
    'offen_fuss_zu': ['HiHat_auf-zu_mittel_300ms_Nr0426-337.1.wav', 'HiHat_auf-zu_mittel_300ms_Nr0426-389.1.wav'],
    'fuss': ['HiHat_Fuss_mittel_140ms_Nr0426-305.1.wav', 'HiHat_Fuss_mittel_140ms_Nr0426-331.1.wav'],
}
OFFEN = {'halboffen', 'offen_fuss_zu'}


def _mono(p, n=None):
    x, sr = sf.read(p, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    if n is not None:
        x = np.pad(x[:n], (0, max(0, n - len(x))))
    return x


_S53_CACHE = {}
_TAMB_REGEL = False
# Standard-Liste der Tamburin-Stile (gilt, wenn ai_kit/HiHat_Tamburin_Stile.json fehlt)
TAMBURIN_STILE = ('Stil_07_Rockers_Militant', 'Stil_14_Vorschlag_tschi-ki', 'Stil_15_Achtel_offen_letzte_Achtel',
                  'Stil_16_Akzent_auf_Zaehlzeiten', 'Stil_17_Akzent_auf_Offbeats', 'Stil_23_16tel_offen_auf_4und')


def _s53_laden(N):
    """4. Dez 2026: 53er-Spuren des ganzen Songs (Hi-Hat, Tamburin, Toms, Snare, Congas, Percussion) – vom
    Schlagzeug-Schritt über HIELTECH_S53_JSON mitgegeben. Fehlen sie, bleibt alles wie vorher."""
    try:
        d = json.loads(os.environ.get('HIELTECH_S53_JSON') or '{}')
    except ValueError:
        d = {}
    key = (N, tuple(sorted(d.items())))
    if key not in _S53_CACHE:
        out = {}
        for k, p in d.items():
            try:
                if p and os.path.isfile(p):
                    out[k] = _mono(p, N)
            except Exception:  # noqa: BLE001
                pass
        _S53_CACHE.clear(); _S53_CACHE[key] = out
    return _S53_CACHE[key]


def _pegel(x, o, lang=.03):
    o = int(max(0, o)); seg = x[o:o + int(lang * SR)]
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else -180.0


def _klang(kit_dir, name):
    x, sr = sf.read(os.path.join(kit_dir, name), always_2d=True)
    if sr != SR:
        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR).T
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    a = np.abs(x.mean(1)); st = max(0, int(np.argmax(a > a.max() * .1)) - 30)
    x = x[st:]
    x = x / (np.abs(x).max() + 1e-9)
    # 3. Dez 2026: Hauptanschlag des Klangs (1-ms-Hülle erreicht 50 % ihrer Spitze). Manche Aufnahmen haben davor ein
    # Vorgeräusch (z. B. Pedal: Fuß-Hi-Hat Nr0426-331.1 18 ms bis zum Anschlag) – gelegt wird der ANSCHLAG auf den
    # Schlag, das Vorgeräusch klingt kurz davor (wie beim echten Schlagzeuger). Rückgabe: (Klang, Vorlauf in Proben)
    w = max(1, int(.001 * SR))
    e = np.sqrt(np.convolve(x.mean(1) ** 2, np.ones(w) / w, 'same'))
    vor = int(np.argmax(e >= 0.5 * e.max())) if e.max() > 0 else 0
    return x, min(vor, int(.04 * SR))


def vorlagen(muster):
    """Je Stil: Wahrscheinlichkeit eines Schlags je (Viertel im Takt, Slot), mittlerer Pegel, Art."""
    V = {}
    for name, m in muster.items():
        beat = 60.0 / m['bpm']; t0 = m['erste_zaehlzeit_s']
        H = np.zeros((4, SLOTS)); O = np.zeros((4, SLOTS)); G = np.zeros((4, SLOTS)); P = {}; A = {}; F = {}
        takte = set()
        for s in m['schlaege']:
            pos = (s['zeit_s'] - t0) / beat
            b = int(np.floor(pos + 1e-6)); sl = int(round((pos - b) * SLOTS))
            if sl == SLOTS:
                b += 1; sl = 0
            if b < 0:
                continue
            takte.add(b // 4); k = (b % 4, sl); G[k] += 1
            if s['pegel_db'] >= -20:
                H[k] += 1
                O[k] += s['art'] in OFFEN
            P.setdefault(k, []).append(s['pegel_db']); A.setdefault(k, []).append(s['art'])
            F.setdefault(k, []).append(pos - b)       # genaue Lage im Viertel (nicht gerundet: Swing-Anteil zählt)
        n = max(1, len(takte))
        V[name] = dict(H=np.clip(H / n, 0, 1), O=np.clip(O / n, 0, 1), G=np.clip(G / n, 0, 1),
                       P={k: float(np.median(v)) for k, v in P.items()},
                       A={k: max(set(v), key=v.count) for k, v in A.items()},
                       F={k: float(np.median(v)) for k, v in F.items()},
                       PS={k: float(np.std(v)) for k, v in P.items()})
    return V


def _raster(D, H, kick):
    """Viertel des Songs: Beat-Erkennung, geglättet, halbes/doppeltes Tempo geprüft, an der Kick verankert
    (dieselben bewährten Schritte wie Schlag für Schlag)."""
    _, bt = librosa.beat.beat_track(y=D.astype(np.float32), sr=SR, units='samples', start_bpm=75)
    bt = np.asarray(bt, float)
    try:
        import schlag_fuer_schlag as sfs
        bt = np.asarray(sfs._beats_glatt(bt), float)
        b2, _ = sfs._raster_pruefen(H, bt.astype(int))
        bt = np.asarray(b2, float)
        if kick is not None and len(kick) > 16:
            b3, _ = sfs._beats_an_kick(bt, list(kick))
            bt = np.asarray(b3, float)
    except Exception:  # noqa: BLE001 – dann nur die Beat-Erkennung
        pass
    return bt


def _anschlag_ausrichten(D, ev, N, fenster_ms=25):
    """Hi-Hat-Schläge an den echten Anschlag in den Höhen des Schlagzeugs legen (Timing-Selbstprüfung)."""
    import scipy.signal as _sg
    if not ev:
        return ev, {'ausgerichtet': 0}
    b_, a_ = _sg.butter(4, [7000 / (SR / 2), min(16000, SR / 2 - 100) / (SR / 2)], 'band')
    hb = _sg.filtfilt(b_, a_, D)
    w = int(.002 * SR)
    e = np.sqrt(np.convolve(hb ** 2, np.ones(w) / w, 'same')) + 1e-9
    le = 20 * np.log10(e)
    st = np.zeros_like(le); st[1:] = np.diff(le) * (SR / 1000)          # Anstieg in dB je ms
    st = np.convolve(st, np.ones(int(.001 * SR)) / int(.001 * SR), 'same')
    fw = int(fenster_ms / 1000 * SR)
    pegel = np.percentile(le, 90)
    neu, vers, ohne = [], [], []
    for j, (s_, d_, a2) in enumerate(ev):
        lo, hi = max(1, s_ - fw), min(N - 1, s_ + fw)
        if hi - lo < 10:
            ohne.append(j); neu.append((s_, d_, a2)); continue
        k = lo + int(np.argmax(st[lo:hi]))
        # klarer Anschlag: steiler Anstieg und danach hörbar (nicht tiefer als 30 dB unter den lauten Hi-Hat-Stellen)
        if st[k] > 0.8 and le[min(N - 1, k + int(.003 * SR))] > pegel - 30:
            vers.append(k - s_); neu.append((int(k), d_, a2))
        else:
            ohne.append(j); neu.append((s_, d_, a2))
    med = int(np.median(vers)) if vers else 0
    for j in ohne:                                                     # ohne klaren Anschlag: typischer Versatz
        s_, d_, a2 = neu[j]; neu[j] = (int(np.clip(s_ + med, 0, N - 1)), d_, a2)
    neu.sort()
    d2 = [neu[0]]
    for x in neu[1:]:                                                  # zwei Schläge auf einem Anschlag → einer
        if x[0] - d2[-1][0] <= int(.02 * SR):
            if x[1] > d2[-1][1]:
                d2[-1] = x
            continue
        d2.append(x)
    v = np.array(vers) / SR * 1000 if vers else np.array([0.0])
    return d2, {'ausgerichtet': len(vers), 'ohne_klaren_anschlag': len(ohne), 'typischer_versatz_ms': round(med / SR * 1000, 1),
                'versatz_ms_10_90': [round(float(np.percentile(v, 10)), 1), round(float(np.percentile(v, 90)), 1)],
                'zusammengelegt': len(neu) - len(d2)}


def ausfuehren(drums_wav, teile_dir, ki_plan, muster_json, kit_dir, ziel_wav, melde=print, faktor=1.0, nur_kosten=False):
    ber = {}
    D = _mono(drums_wav); N = len(D)
    H = _mono(os.path.join(teile_dir, 'hihat.flac'), N)
    K = _mono(os.path.join(teile_dir, 'kick.flac'), N)
    kick = librosa.onset.onset_detect(y=K, sr=SR, hop_length=256, units='samples', backtrack=False, delta=.07)
    plan = json.load(open(ki_plan)) if ki_plan and os.path.isfile(ki_plan) else {}
    ki_hh = np.array(sorted(int(t * SR) for t in (plan.get('adtof') or {}).get('hihat', [])))
    # Hi-Hat-Anschläge im Song: Trennung (laut genug) + KI (Spur und ganzer Song)
    on = librosa.onset.onset_detect(y=H, sr=SR, hop_length=128, units='samples', backtrack=False, delta=.05)
    pk = np.array([20 * np.log10(np.abs(H[o:o + 1500]).max() + 1e-9) for o in on]) if len(on) else np.zeros(0)
    on = on[pk > (np.percentile(pk, 99) - 15 if len(pk) else 0)]
    # Grundlage ist die KI (hört Spur und ganzen Song, keine Trenn-Reste); die Trennung nur, wenn die KI kaum etwas hört
    ev = np.array(sorted(set(ki_hh.tolist()) | (set(on.tolist()) if len(ki_hh) < 0.5 * len(on) else set())), dtype=float)
    if len(ev):
        keep = [0]
        for i in range(1, len(ev)):
            if ev[i] - ev[keep[-1]] > .03 * SR:
                keep.append(i)
        ev = ev[keep]

    # 4. Dez 2026 (Inhaber, Mama Afrika Calling): SONDERFALL „Tamburin deckt die Hi-Hat zu“ – es gibt im Song ein
    # Tamburin (53er), und die 53er-Trennung findet keine eigene Hi-Hat (≥ 20 dB leiser als die getrennte Hi-Hat-Spur, die
    # Hi-Hat steckt mit im Tamburin). Nur dann greifen die Tamburin-Regeln unten; alle anderen Songs bleiben wie bisher.
    S53 = _s53_laden(N)
    _hh53, _tb = S53.get('hh'), S53.get('tambourine')
    _r = lambda x_: np.sqrt(np.mean(x_ ** 2)) + 1e-12
    _deckt = bool(_hh53 is not None and _tb is not None and 20 * np.log10(_r(_tb) / _r(H)) > -20
                  and 20 * np.log10(_r(_hh53) / _r(H)) <= -20)
    ber['tamburin_deckt_hihat'] = _deckt

    # offen/halboffen: nicht nach fester Zeit (die getrennte Spur hat Hall und Reste), sondern im Vergleich zu den
    # anderen Hi-Hat-Schlägen DIESES Songs – klingt ein Schlag 120–200 ms danach deutlich (≥ 6 dB) länger nach als
    # die meisten, war die Hi-Hat offen
    _evs = np.sort(ev)

    def _nach(o):                                # nur bis kurz vor dem nächsten Schlag messen (sonst zählt der mit)
        o = int(o); j = np.searchsorted(_evs, o, side='right')
        ende = min(o + int(.2 * SR), int(_evs[j]) - int(.01 * SR) if j < len(_evs) else N)
        if ende - (o + int(.07 * SR)) < int(.03 * SR):
            return None
        a_ = np.abs(H[o:o + 1500]).max() + 1e-9; b_ = np.sqrt(np.mean(H[o + int(.07 * SR):ende] ** 2)) + 1e-12
        return 20 * np.log10(b_ / a_)
    _nv = {int(o): _nach(o) for o in ev if int(o) + int(.2 * SR) < N}
    _nv = {k: v for k, v in _nv.items() if v is not None}
    _nmed = float(np.median(list(_nv.values()))) if _nv else 0.0

    def offen(o):
        v = _nv.get(int(o))
        return v is not None and v >= _nmed + 6
    bt = _raster(D, H, kick)
    if len(bt) < 8:
        raise RuntimeError('zu wenige Viertel erkannt')
    # C: Raster bis zum Song-Anfang und -Ende verlängern (sonst fehlt die Hi-Hat vor dem ersten erkannten Beat)
    _qm = float(np.median(np.diff(bt)))
    vor = []
    while bt[0] - _qm * (len(vor) + 1) > -_qm:
        vor.insert(0, bt[0] - _qm * (len(vor) + 1))
    nach = []
    while bt[-1] + _qm * (len(nach) + 1) < N + _qm:
        nach.append(bt[-1] + _qm * (len(nach) + 1))
    bt = np.concatenate([np.array(sorted(vor)), bt, np.array(nach)])
    ber['raster_verlaengert'] = [len(vor), len(nach)]
    # D: der Stil kann im Song halb so schnell oder doppelt so schnell liegen wie die erkannten Viertel
    #   (z. B. „tschi-ki“ auf jedem Achtel statt jedem Viertel) – das Raster wird dafür umgerechnet
    if faktor == 2.0:
        bt = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
    elif faktor in (0.5, -0.5):
        bt = bt[(0 if faktor > 0 else 1)::2]
    ber['raster_faktor'] = faktor
    q = np.diff(bt)
    # Raster genau auf die Hi-Hat legen: der Drummer spielt oft etwas vor/hinter der Kick – die Lage der Schläge auf
    # Zählzeit und Achtel bestimmt die Verschiebung (sonst landen 16tel zwischen gerade und Triole)
    if len(ev) > 16:
        i_ = np.clip(np.searchsorted(bt, ev) - 1, 0, len(q) - 1); ph = (ev - bt[i_]) / q[i_]
        z = np.exp(2j * np.pi * 2 * ph)                 # Zählzeit und Achtel zusammen (Periode halbes Viertel)
        nah = np.abs(((ph * 2 + .5) % 1) - .5) < .15
        if nah.sum() > 8:
            vers = np.angle(z[nah].mean()) / (2 * np.pi) / 2
            bt = bt + vers * np.median(q); q = np.diff(bt)
            ber['raster_verschiebung_ms'] = round(float(vers * np.median(q) / SR * 1000), 1)
    # je Viertel: Schlag-Raster (Slot) und offen
    nb = len(q)
    S = np.zeros((nb, SLOTS)); Oo = np.zeros((nb, SLOTS)); TR = {}
    for o in ev:
        i = int(np.searchsorted(bt, o) - 1)
        if i < 0 or i >= nb:
            continue
        ph = (o - bt[i]) / q[i]; sl = int(round(ph * SLOTS))
        if ph >= 0.93 and i + 1 < nb:                    # D: Schlag knapp vor dem Viertel gehört zum Viertel (früh gespielt)
            i += 1; ph = (o - bt[i]) / q[i]; sl = 0
        if sl == SLOTS:
            i += 1; sl = 0
            if i >= nb:
                continue
        if abs(ph * SLOTS - round(ph * SLOTS)) > 0.45:
            continue
        S[i, sl] = 1; TR[(i, sl)] = int(o)
        if offen(o):
            Oo[i, sl] = 1
    # 4. Dez 2026 (Inhaber, Mama Afrika Calling): Hi-Hat und Tamburin spielen ZUSAMMEN – das Tamburin füllt die Lücken
    # leise und gleichmäßig, die Hi-Hat setzt die lauten Schläge. Gibt es im Song ein Tamburin (53er), wird je Stelle im
    # Viertel gemessen, wie laut die Schläge dort im Mittel sind: Stellen, die regelmäßig gespielt werden, aber ≥ 10 dB
    # leiser sind als die lautesten Stellen, sind die Tamburin-Schicht – sie zählen für den Hi-Hat-Stil nicht.
    ber['tamburin_schicht'] = None
    if _deckt and len(TR) > 32:
        _tbr = np.sqrt(np.mean(_tb ** 2)) + 1e-12; _hr = np.sqrt(np.mean(H ** 2)) + 1e-12
        if 20 * np.log10(_tbr / _hr) > -20:                     # Tamburin hörbar im Verhältnis zur Hi-Hat-Spur
            _pl = {k_: _pegel(H, o_, .025) for k_, o_ in TR.items()}
            _nviert = max(1, int(np.sum(S.sum(1) > 0)))
            st_ = {}
            for (i_, sl_), v_ in _pl.items():
                st_.setdefault(sl_, []).append(v_)
            med = {sl_: float(np.median(v_)) for sl_, v_ in st_.items() if len(v_) >= 0.2 * _nviert}
            if len(med) >= 3:
                top = max(med.values())
                # 4. Dez (Inhaber: „Hi-Hat muss nicht schnell sein – mit Tamburin wirkt es schnell“): mit Tamburin zählen
                # für den Stil nur die lauten Hi-Hat-Stellen (höchstens 6 dB unter der lautesten)
                leise = {sl_ for sl_, m_ in med.items() if m_ <= top - 10}
                raus = [k_ for k_ in TR if k_[1] in leise]
                if leise and len(raus) <= 0.7 * len(TR):
                    for k_ in raus:
                        S[k_] = 0; Oo[k_] = 0; TR.pop(k_)
                ber['tamburin_schicht'] = {'stellen_db': {str(k_): round(v_ - top, 1) for k_, v_ in sorted(med.items())},
                                           'tamburin_stellen': sorted(int(x_) for x_ in leise), 'schlaege_raus': len(raus)
                                           if leise and len(raus) <= 0.7 * (len(TR) + len(raus)) else 0}
    _M = json.load(open(muster_json))
    V = vorlagen(_M)
    namen = list(V)
    # D: Vorschlag (leiser Schlag ≤ 0,3 Viertel vor einem ≥ 6 dB lauteren) liegt in ms fest, nicht im Tempo –
    # er wird für dieses Song-Raster neu gesetzt (gleicher ms-Abstand vor seinem Hauptschlag)
    _bl = float(np.median(q)) / SR
    for nm in namen:
        bpm_ = _M[nm]['bpm']; Vn = V[nm]
        ks = sorted(Vn['A'], key=lambda k: k[0] + Vn['F'][k])
        neu = {}
        for j_, k in enumerate(ks):
            n_k = ks[(j_ + 1) % len(ks)]
            pos, npos = k[0] + Vn['F'][k], n_k[0] + Vn['F'][n_k] + (4 if j_ + 1 == len(ks) else 0)
            gap = npos - pos
            if 0 < gap <= 0.3 and Vn['P'][k] <= Vn['P'][n_k] - 6:
                ms = gap * 60.0 / bpm_
                p2 = (npos - ms / _bl) % 4
                bb2 = int(np.floor(p2 + 1e-6)); fr2 = p2 - bb2; sl2 = int(round(fr2 * SLOTS)) % SLOTS
                neu[k] = (bb2 % 4, sl2, fr2)
        for k, (bb2, sl2, fr2) in neu.items():
            for d_ in ('A', 'P', 'F'):
                v_ = Vn[d_].pop(k)
                Vn[d_][(bb2, sl2)] = fr2 if d_ == 'F' else v_
            for d_ in ('G', 'H', 'O'):
                g_ = Vn[d_][k]; Vn[d_][k] = 0; Vn[d_][bb2, sl2] = max(Vn[d_][bb2, sl2], g_)
            if 'PS' in Vn:
                Vn['PS'][(bb2, sl2)] = Vn['PS'].pop(k, 1.0)

    # Vergleich Schlag für Schlag (nicht Kästchen für Kästchen): je Viertel die Stellen der Song-Schläge gegen die
    # Stellen des Stils. Ein Song-Schlag, den der Stil nicht hat, kostet 1; ein Stil-Schlag, den der Song nicht hat,
    # kostet weniger (leise Schläge hört auch die KI nicht immer: laut 0,6, leise 0,25); offen/zu falsch 0,3.
    for nm in namen:
        evs = []
        for (bb, sl), art in V[nm]['A'].items():
            if V[nm]['G'][bb, sl] >= 0.5:
                evs.append((bb, V[nm]['F'][(bb, sl)], V[nm]['P'][(bb, sl)], art in OFFEN))
        V[nm]['ev'] = evs
    # Lautstärke je Song-Schlag (Hi-Hat-Spur), bezogen auf die lauten Schläge des Songs → Betonung vergleichen
    import scipy.signal as _sg
    _bh, _ah = _sg.butter(4, 6000 / (SR / 2), 'high')
    # D: Betonung im ganzen Schlagzeug. 4. Dez: deckt das Tamburin die Hi-Hat zu, aus der getrennten Hi-Hat-Spur – im
    # ganzen Schlagzeug übertönen Kick/Snare die leisen Hi-Hat-Schläge (gemessen: Shuffle-„a“ −25 dB statt −6 dB)
    _bq = H if _deckt else D
    ber['betonung_aus'] = 'Hi-Hat-Spur' if _deckt else 'ganzes Schlagzeug'
    _Dh = _sg.lfilter(_bh, _ah, _bq)
    _lv = {k_: 20 * np.log10(np.abs(_Dh[int(o):int(o) + 700]).max() + 1e-9) for k_, o in TR.items()}
    _l90 = float(np.percentile(list(_lv.values()), 90)) if _lv else 0.0
    SE = {}
    for (i, sl), o in TR.items():
        SE.setdefault(i, []).append(((o - bt[i]) / q[i], bool(Oo[i, sl]), _lv[(i, sl)] - _l90))
    TOL = 0.09

    def abstand(k, nm, r):
        c = 0.0
        for b in range(4):
            i = k + b; tb = (b + r) % 4
            tev = [e for e in V[nm]['ev'] if e[0] == tb]
            sev = list(SE.get(i, []))
            frei = [True] * len(sev)
            for _, fr, lv, op in tev:
                j = min(range(len(sev)), key=lambda x: abs(sev[x][0] - fr), default=None)
                tol_ = max(TOL, 0.07 * SR / q[min(i, len(q) - 1)])   # D: Vorschlag liegt in ms fest, nicht im Tempo
                if j is not None and frei[j] and abs(sev[j][0] - fr) <= tol_:
                    frei[j] = False
                    # genaue Lage in Zeit (nicht in Viertel-Anteil → tempo-unabhängig), Klang offen/zu zählt nicht
                    c += 3 * abs(sev[j][0] - fr) * (q[min(i, len(q) - 1)] / SR) / 0.8
                    c += min(1.0, 0.08 * abs(sev[j][2] - lv))   # Betonung laut/leise (im ganzen Schlagzeug gemessen)
                else:
                    c += 0.6 if lv > -10 else 0.35
            c += sum(frei)
        return c
    # je Takt (4 Viertel) und Stil: Abstand bei der besten Lage im Takt
    takte = list(range(0, nb - 3, 4))
    aktiv = np.array([S[k:k + 4].sum() >= 2 for k in takte])
    if not aktiv.any():
        raise RuntimeError('keine Hi-Hat im Song gehört')
    DM = {}; RM = {}
    for nm in namen:
        dd, rr = [], []
        for k in takte:
            v = [abstand(k, nm, r) for r in range(4)]
            dd.append(min(v)); rr.append(int(np.argmin(v)))
        DM[nm] = np.array(dd); RM[nm] = np.array(rr)
    # Haupt-Stil = bester über den ganzen Song (ein Song hat meist 1–2 Stile; einzelne Takte entscheiden nicht)
    # 4. Dez 2026 (Inhaber): spielt ein Tamburin mit (Tamburin-Schicht gefunden), spielt der Schlagzeuger meist eine RUHIGE
    # Hi-Hat auf der Zählzeit (1, 2, 3, 4 – meist zu, ein Schlag im Takt halb offen); das Tamburin macht es schnell.
    # Dann kommen nur ruhige eigene Stile in Frage: genau 1 kräftiger Schlag je Viertel und ein Schlag auf der 1
    # (aus den Stil-Aufnahmen gemessen, nicht nach Namen). Gilt für jeden Song mit Tamburin.
    tamb_regel = bool(_deckt and ber.get('tamburin_schicht') and ber['tamburin_schicht'].get('tamburin_stellen'))
    if tamb_regel:
        # 4. Dez 2026 abends (Inhaber, nach Hörtest Mama Afrika Calling): deckt ein Tamburin die Hi-Hat zu, wählt die App
        # nur aus den „Tamburin-Stilen“ (eigene Liste in ai_kit/HiHat_Tamburin_Stile.json, vom Inhaber ausgesucht) – den,
        # der am besten zu den lauten Hi-Hat-Schlägen passt. Der Stil spielt durch, so wie er aufgenommen ist.
        try:
            ts_ = json.load(open(os.path.join(kit_dir, 'HiHat_Tamburin_Stile.json')))['stile']
        except Exception:  # noqa: BLE001
            ts_ = list(TAMBURIN_STILE)
        ts_ = [n_ for n_ in ts_ if n_ in namen]
        if ts_:
            namen = ts_
            ber['tamburin_regel'] = {'tamburin_stile': ts_}
        else:
            tamb_regel = False
    summe = {nm: float(DM[nm][aktiv].sum()) for nm in namen}
    _n_song = max(1, int(sum(S[k:k + 4].sum() for k, a_ in zip(takte, aktiv) if a_)))
    global _TAMB_REGEL
    _TAMB_REGEL = tamb_regel
    if nur_kosten:
        return {nm: v / _n_song for nm, v in summe.items()}
    haupt = min(summe, key=summe.get)
    ber['abstand_je_stil'] = {k: round(v, 1) for k, v in sorted(summe.items(), key=lambda x: x[1])[:6]}
    nm_ = [haupt if a_ else None for a_ in aktiv]
    # zweiter/dritter Stil nur für einen ganzen Songteil (≥ 8 Takte am Stück), der dort klar besser passt (≥ 20 %)
    erlaubt = [haupt]
    W = 8
    for _ in range(2):
        best = None
        for nm in namen:
            if nm in erlaubt:
                continue
            for j in range(0, len(takte) - W + 1):
                fen = [i for i in range(j, j + W) if aktiv[i] and nm_[i] == haupt]
                if len(fen) < W - 1:
                    continue
                g = DM[haupt][fen].sum(); d = DM[nm][fen].sum()
                if d <= 0.8 * g and (best is None or g - d > best[0]):
                    best = (g - d, nm, j)
        if not best:
            break
        _, nm, j = best
        # den Teil nach links/rechts erweitern, solange der Stil dort besser passt
        lo, hi = j, j + W
        while lo > 0 and aktiv[lo - 1] and DM[nm][lo - 1] < DM[haupt][lo - 1]:
            lo -= 1
        while hi < len(takte) and aktiv[hi] and DM[nm][hi] < DM[haupt][hi]:
            hi += 1
        for i in range(lo, hi):
            if aktiv[i]:
                nm_[i] = nm
        erlaubt.append(nm)
    fest = [(DM[n_][i], n_, RM[n_][i]) if n_ else None for i, n_ in enumerate(nm_)]
    # Drehung (Lage im Takt) einheitlich: die häufigste Drehung je Stil
    rot = {}
    for f, n_ in zip(fest, nm_):
        if f and n_ and f[1] == n_:
            rot.setdefault(n_, []).append(f[2])
    rot = {k: max(set(v), key=v.count) for k, v in rot.items()}
    # Pausen: nur ein Takt ohne Hi-Hat in Trennung UND KI ist eine echte Pause; einzelne leere Takte zwischen zwei
    # Hi-Hat-Takten mit sehr wenig Anschlägen werden durchgespielt
    for j in range(1, len(nm_) - 1):
        if nm_[j] is None and nm_[j - 1] and nm_[j + 1] and S[takte[j]:takte[j] + 4].sum() >= 1:
            nm_[j] = nm_[j - 1]
    # C (Gefühl des Schlagzeugers): je Stil-Schlag die typische Lage der echten Song-Schläge an dieser Stelle (Median,
    # höchstens 1/6 Viertel vom Stil entfernt) – der Stil bestimmt Klang und Betonung, der Schlagzeuger die Lage
    _song_ph = {}
    for i_, lst in SE.items():
        for ph_, _, _ in lst:
            _song_ph.setdefault(i_, []).append(ph_)
    LAGE = {}
    for k, n_ in zip(takte, nm_):
        if not n_:
            continue
        r = rot.get(n_, 0)
        for b_ in range(4):
            i = k + b_; tb = (b_ + r) % 4
            for (bb, sl), art in V[n_]['A'].items():
                if bb != tb or V[n_]['G'][bb, sl] < 0.5:
                    continue
                fr = V[n_]['F'][(bb, sl)]
                ps_ = _song_ph.get(i, [])
                if ps_:                                      # nur der nächste Song-Schlag zählt
                    d_ = min((p_ - fr for p_ in ps_), key=abs)
                    if abs(d_) <= 1 / 8:
                        LAGE.setdefault((n_, bb, sl), []).append(d_)
    LAGE = {k: float(np.median(v)) for k, v in LAGE.items() if len(v) >= 4}
    if tamb_regel:
        LAGE = {}          # 4. Dez (Inhaber: „soll im Takt bleiben“): mit Tamburin genau auf der Zählzeit
        # Raster gleichmäßig machen: die erkannten Zählzeiten schwanken (gemessen 0,35–0,48 s bei festem Tempo) – je
        # Zählzeit eine Gerade durch die 16 Zählzeiten um sie herum (folgt langsamen Tempo-Änderungen, nicht dem Zittern)
        _bt0 = bt.copy(); _n = len(bt); _bt = np.empty(_n)
        for i_ in range(_n):
            a_, e_ = max(0, i_ - 8), min(_n, i_ + 9)
            ii_ = np.arange(a_, e_); c_ = np.polyfit(ii_, _bt0[a_:e_], 1)
            _bt[i_] = c_[0] * i_ + c_[1]
        bt = _bt; q = np.diff(bt)
        ber['tamburin_regel']['raster_geglaettet_ms'] = round(float(np.median(np.abs(_bt - _bt0)) / SR * 1000), 1)
        # 4. Dez abends (Inhaber: „raus aus dem Takt – rechne es mit der Kick“): die Kick liegt auf Zählzeit oder „und“.
        # Gemessen, wo die Kicks im Achtel-Raster liegen (Kreis-Mittel); liegen sie einheitlich daneben, wird das ganze
        # Raster um diesen Betrag verschoben (höchstens eine Sechzehntel), so dass Zählzeit und Kick zusammenfallen.
        try:                                   # Kick-Schläge, die die KI hört (nur echte Kick, kein Übersprechen)
            _kk = np.array(sorted(set((json.load(open(ki_plan)).get('adtof') or {}).get('kick') or [])), float) * SR
        except Exception:  # noqa: BLE001
            _kk = np.asarray(kick if kick is not None else [], float)
        if len(_kk) >= 8:
            _i = np.searchsorted(bt, _kk) - 1
            _ok = (_i >= 0) & (_i < len(q))
            if _ok.sum() >= 8:
                _fr = (_kk[_ok] - bt[_i[_ok]]) / (q[_i[_ok]] / 2)          # Lage in Achteln
                _z = np.mean(np.exp(2j * np.pi * _fr)); _R = float(np.abs(_z))
                _phi = float(np.angle(_z) / (2 * np.pi))                    # −0,5 … 0,5 Achtel
                _sh = _phi * float(np.median(q)) / 2
                ber['tamburin_regel']['kick_lage_ms'] = round(_sh / SR * 1000, 1)
                ber['tamburin_regel']['kick_einheitlich'] = round(_R, 2)
                # Raster an die Kick anpassen: jede Kick gehört zu einer Achtel; je Zählzeit eine Gerade durch die Kicks der
                # ±16 Zählzeiten um sie herum (Zeit über Achtel-Nummer) – Tempo und Lage kommen so aus der Kick, auch wenn
                # das erkannte Tempo leicht daneben liegt (gemessen: Kick wandert in 80 s um 0,18 Zählzeiten)
                for _it in range(2):
                    _i = np.searchsorted(bt, _kk) - 1; _ok = (_i >= 0) & (_i < len(q))
                    _e = np.round(2 * (_i[_ok] + (_kk[_ok] - bt[_i[_ok]]) / q[_i[_ok]]))
                    _tk = _kk[_ok]
                    _neu = bt.copy()
                    for i_ in range(len(bt)):
                        _m = np.abs(_e - 2 * i_) <= 32
                        if _m.sum() >= 6 and len(np.unique(_e[_m])) >= 3:
                            c_ = np.polyfit(_e[_m], _tk[_m], 1)
                            if abs(c_[0] * 2 - float(np.median(q))) < 0.1 * float(np.median(q)):
                                _neu[i_] = c_[0] * 2 * i_ + c_[1]
                    bt = _neu; q = np.diff(bt)
                _i = np.searchsorted(bt, _kk) - 1; _ok = (_i >= 0) & (_i < len(q))
                _fr2 = (_kk[_ok] - bt[_i[_ok]]) / (q[_i[_ok]] / 2)
                _fr2 = (_fr2 + 0.5) % 1 - 0.5
                ber['tamburin_regel']['kick_abstand_nachher_ms'] = round(float(np.median(np.abs(_fr2))) * float(np.median(q)) / 2 / SR * 1000, 1)
    ber['lage_vom_schlagzeuger_ms'] = {f"{k[1]}.{k[2]}": round(v * float(np.median(q)) / SR * 1000, 1) for k, v in LAGE.items() if k[0] == haupt}
    # spielen
    kl = {a: [_klang(kit_dir, n) for n in v] for a, v in KLAENGE.items()}
    # B (Gefühl): je Stelle der typische Pegel der echten Song-Anschläge – ein Schlag, der im Song lauter/leiser ist
    # als sonst an dieser Stelle, wird auch hier lauter/leiser (70 %, höchstens ±4 dB); Schläge ohne Original
    # bekommen die natürliche Streuung der eigenen Stil-Aufnahme (höchstens ±1,5 dB)
    _sl_med = {}
    for (i_, sl_), v_ in _lv.items():
        _sl_med.setdefault(sl_, []).append(v_)
    _sl_med = {k_: float(np.median(v_)) for k_, v_ in _sl_med.items()}
    _rng = np.random.default_rng(7)
    _benutzt = set()
    y = np.zeros((N + 2 * SR, 2)); ev_out = []
    for k, n_ in zip(takte, nm_):
        if not n_:
            continue
        r = rot.get(n_, 0); Vn = V[n_]
        for b in range(4):
            i = k + b
            if i >= nb:
                break
            tb = (b + r) % 4
            for sl in range(SLOTS):
                key = (tb, sl)
                if key not in Vn['A'] or Vn['G'][key] < 0.5:      # nur Schläge, die der Stil in jedem Takt spielt
                    continue
                t = bt[i] + (Vn['F'][key] + LAGE.get((n_, tb, sl), 0.0)) * q[i]
                db = Vn['P'][key]
                # auf den echten Anschlag einrasten (Spielgefühl): nächster Song-Schlag in diesem Viertel, höchstens
                # 1/8 Viertel entfernt (bei 72 BPM ≈ 100 ms), jeder echte Anschlag nur einmal
                kand = [(abs(o_ - t), s_) for (i2, s_), o_ in TR.items() if i2 == i and (i2, s_) not in _benutzt]
                if kand:
                    dd_, s_ = min(kand)
                    if dd_ <= (.03 * SR if tamb_regel else q[i] / 8):
                        _benutzt.add((i, s_)); t = TR[(i, s_)]
                        db += float(np.clip(0.7 * (_lv[(i, s_)] - _sl_med.get(s_, _lv[(i, s_)])), -4, 4))
                    else:
                        db += float(np.clip(_rng.normal(0, 1.0), -1.5, 1.5))
                else:
                    db += float(np.clip(_rng.normal(0, 1.0), -1.5, 1.5))
                ev_out.append((int(t), db, Vn['A'][key]))
    ev_out.sort()
    # 4. Dez 2026 abends (Inhaber): Sonderfall Tamburin – an RUHIGEN Stellen des Songs (Anfang, Mitte oder Ende, kaum
    # Instrumente) spielt der Stil nur seine geschlossenen Schläge, kein halb Offen, bis der Song wieder voll ist.
    # Ruhig = Takt im ganzen Song ≥ 6 dB leiser als die lauten Takte (75 %-Wert), mindestens 2 Takte am Stück.
    if tamb_regel and ev_out:
        _sp = os.path.join(os.path.dirname(ki_plan), 'ki_song.wav')
        try:
            _so = _mono(_sp, N) if os.path.isfile(_sp) else None
        except Exception:  # noqa: BLE001
            _so = None
        if _so is not None:
            _tk = [k_ for k_, n_ in zip(takte, nm_) if n_ and k_ + 4 < len(bt)]
            _db = {k_: 20 * np.log10(np.sqrt(np.mean(_so[int(bt[k_]):int(bt[k_ + 4])] ** 2)) + 1e-12) for k_ in _tk}
            if len(_db) >= 4:
                _ref = float(np.percentile(list(_db.values()), 75))
                _ru = [k_ for k_ in _tk if _db[k_] <= _ref - 6]
                _ruhig = set()
                for k_ in _ru:                           # nur, wenn mindestens 2 ruhige Takte nebeneinander liegen
                    if (k_ - 4) in _ru or (k_ + 4) in _ru:
                        _ruhig.add(k_)
                if _ruhig:
                    _gr = [(int(bt[k_]), int(bt[k_ + 4])) for k_ in sorted(_ruhig)]
                    _vor = len(ev_out)
                    ev_out = [e_ for e_ in ev_out if not (e_[2] in OFFEN and any(a_ <= e_[0] < b_ for a_, b_ in _gr))]
                    ber['tamburin_regel']['ruhige_takte'] = [round(bt[k_] / SR, 1) for k_ in sorted(_ruhig)]
                    ber['tamburin_regel']['ruhig_offen_weg'] = _vor - len(ev_out)
    # C: zwei Stil-Schläge auf demselben Anschlag (≤ 30 ms) → nur einer (der lautere), sonst klingt es doppelt
    _d = []
    for e_ in ev_out:
        if _d and e_[0] - _d[-1][0] <= .03 * SR:
            if e_[1] > _d[-1][1]:
                _d[-1] = e_
            continue
        _d.append(e_)
    ber['doppelt_raus'] = len(ev_out) - len(_d); ev_out = _d
    # C: Stelle im Takt, die der Schlagzeuger (fast) jeden Takt spielt, der Stil aber nicht → dazu (Klang „zu“ des
    # Stils, Pegel aus dem Song); Stelle, die der Stil spielt, der Schlagzeuger aber (fast) nie → weg.
    # Gezählt je Lage im Takt (Viertel 0–3 + 12tel-Stelle), nur in Takten mit Hi-Hat. Gilt für jeden Song gleich.
    _ton = np.array([e_[0] for e_ in ev_out], float)
    _tak_von = {}
    for k, n_ in zip(takte, nm_):
        for b_ in range(4):
            _tak_von[k + b_] = (k, n_)
    def _pos(o):
        i = int(np.searchsorted(bt, o) - 1)
        if i < 0 or i >= nb or i not in _tak_von or not _tak_von[i][1]:
            return None
        return (i - _tak_von[i][0], int(round((o - bt[i]) / q[i] * SLOTS)) % SLOTS)
    n_aktiv = max(1, sum(1 for n_ in nm_ if n_))
    fehlt = {}
    for o in TR.values():
        if len(_ton) and np.min(np.abs(_ton - o)) <= .03 * SR:
            continue
        p_ = _pos(o)
        if p_:
            fehlt.setdefault(p_, []).append(o)
    dazu = 0
    for p_, os_ in fehlt.items():
        if len(os_) >= 0.5 * n_aktiv and not tamb_regel:      # mit Tamburin: ruhig bleiben, nichts dazu
            for o in os_:
                i = int(np.searchsorted(bt, o) - 1); sl_ = int(round((o - bt[i]) / q[i] * SLOTS)) % SLOTS
                lv = _lv.get((i, sl_), _l90 - 6)
                ev_out.append((int(o), float(np.clip(lv - _l90, -20, 0)), 'zu')); dazu += 1
    _song = np.array(sorted(TR.values()), float)
    nie = {}
    for j_, e_ in enumerate(ev_out):
        p_ = _pos(e_[0])
        if p_:
            ok_ = len(_song) and np.min(np.abs(_song - e_[0])) <= .04 * SR
            nie.setdefault(p_, []).append((j_, ok_))
    weg = set()
    for p_, lst in nie.items():
        if tamb_regel:
            break          # 4. Dez abends: mit Tamburin spielt der Stil durch (Hi-Hat-Schläge im Original kaum zu hören)
        if len(lst) >= 0.5 * n_aktiv and sum(ok_ for _, ok_ in lst) <= 0.2 * len(lst):
            weg |= {j_ for j_, ok_ in lst if not ok_}
    ev_out = sorted(e_ for j_, e_ in enumerate(ev_out) if j_ not in weg)
    ber['stellen_dazu'] = dazu; ber['stellen_weg'] = len(weg)
    # E (Inhaber 3. Dez): ein Schlagzeuger stoppt die Hi-Hat NICHT zwischendurch – nur
    #   a) im Fill: Toms oder ≥ 2 Snare-Schläge im Viertel (beide Hände an den Trommeln) → nur echte Hi-Hat-Anschläge
    #   b) bei Song-Stille: ganzes Schlagzeug im Viertel ≥ 25 dB leiser als sonst → keine Hi-Hat
    #   c) Becken-Schlag: nur der eine Hi-Hat-Schlag auf dem Becken (≤ 40 ms) fällt weg, danach weiter
    _ad = plan.get('adtof') or {}
    def _je_viertel(lst):
        c = {}
        for t_ in lst or []:
            i_ = int(np.searchsorted(bt, t_ * SR) - 1)
            if 0 <= i_ < nb:
                c[i_] = c.get(i_, 0) + 1
        return c
    # 4. Dez 2026 (Sonderfall Tamburin): Hand-Trommeln (Congas/Percussion, 53er) sind kein Fill des Schlagzeugers – ein KI-Tom/Snare-Schlag
    # zählt nur, wenn die 53er-Tom/Snare dort nicht klar leiser ist als Congas + Percussion (≥ 6 dB). Ohne 53er wie bisher.
    _hand = [S53[k_] for k_ in ('congas', 'percussion') if k_ in S53]
    _hand = (sum(_hand) if _hand and _deckt else None)            # nur im Sonderfall „Tamburin deckt die Hi-Hat“
    def _echt(lst, k53):
        if _hand is None or k53 not in S53 or not lst:
            return lst
        return [t_ for t_ in lst if _pegel(S53[k53], t_ * SR, .05) >= _pegel(_hand, t_ * SR, .05) - 6]
    _tl, _sl = _echt(_ad.get('toms'), 'toms'), _echt(_ad.get('snare'), 'snare')
    ber['fill_hand_trommeln_raus'] = {'toms': len(_ad.get('toms') or []) - len(_tl or []),
                                      'snare': len(_ad.get('snare') or []) - len(_sl or [])}
    _toms, _snare = _je_viertel(_tl), _je_viertel(_sl)
    fill = {i_ for i_ in range(nb) if _toms.get(i_, 0) >= 1 or _snare.get(i_, 0) >= 2}
    def _rms_viertel(i_):                               # 3. Dez: Viertel vor 0:00 / nach dem Ende sicher schneiden
        a_ = int(np.clip(bt[i_], 0, len(D))); e_ = int(np.clip(bt[i_ + 1], 0, len(D)))
        return float(np.sqrt(np.mean(D[a_:e_] ** 2))) + 1e-9 if e_ > a_ else 1e-9
    _rD = np.array([_rms_viertel(i_) for i_ in range(nb)])
    _medD = float(np.median(_rD[_rD > 1e-6])) if np.any(_rD > 1e-6) else 1.0
    stille = {i_ for i_ in range(nb) if 20 * np.log10(_rD[i_] / _medD) < -25}
    _becken = np.array(sorted(t_ * SR for t_ in (_ad.get('becken') or [])))
    _echt = set(int(o) for o in TR.values())
    vorher = len(ev_out); neu_ = []; w_f = w_s = w_b = 0
    for e_ in ev_out:
        i_ = int(np.searchsorted(bt, e_[0]) - 1)
        if i_ in stille:
            w_s += 1; continue
        if i_ in fill and int(e_[0]) not in _echt:
            w_f += 1; continue
        if len(_becken) and np.min(np.abs(_becken - e_[0])) <= .04 * SR and int(e_[0]) not in _echt:
            w_b += 1; continue
        neu_.append(e_)
    ev_out = neu_
    ber['stopp'] = {'fill_viertel': len(fill), 'stille_viertel': len(stille), 'weg_fill': w_f, 'weg_stille': w_s,
                    'weg_becken': w_b}
    # 3. Dez 2026 (App-Absturz „shapes (0,2)“): Schläge vor 0:00 oder nach dem Song-Ende (aus der Raster-
    # Verlängerung) werden verworfen, bevor geschrieben wird; Werte sicher als Zahl
    _vor_n = len(ev_out)
    ev_out = sorted((int(s_), float(d_) if np.isfinite(d_) else -20.0, a_) for s_, d_, a_ in ev_out
                    if 0 <= int(s_) < N and a_ in kl)
    ber['ausserhalb_verworfen'] = _vor_n - len(ev_out)
    # 3. Dez 2026 (Inhaber: Hi-Hat-Timing muss mit Kick/Rim zusammen klingen): TIMING-SELBSTPRÜFUNG wie bei der Kick.
    # Jeder Hi-Hat-Schlag wird an den echten Anschlag in den Höhen (7–16 kHz) des Schlagzeugs gelegt (±25 ms, steilster
    # Anstieg). Ohne klaren Anschlag wird der typische Versatz der übrigen Schläge ausgeglichen. So liegt die Hi-Hat
    # dort, wo der Schlagzeuger sie gespielt hat – und damit genau mit Kick und Rim zusammen. Gilt für jeden Song.
    ev_out, ber['timing_hihat'] = _anschlag_ausrichten(D, ev_out, N)
    zl = {}
    for j, (s, db, art) in enumerate(ev_out):
        pool = kl[art]; x, vor = pool[zl.get(art, 0) % len(pool)]; x = x * 10 ** ((db - 6) / 20)
        zl[art] = zl.get(art, 0) + 1
        if art in OFFEN and j + 1 < len(ev_out):
            n_ = ev_out[j + 1][0] - s + vor + int(.01 * SR); x = x[:max(1, n_)].copy(); f_ = min(int(.012 * SR), len(x))
            x[-f_:] *= np.linspace(1, 0, f_)[:, None]
        s = s - vor                                   # Anschlag des Klangs genau auf den Schlag (Vorgeräusch davor)
        if s < 0:
            x = x[-s:]; s = 0
        e = min(len(y), s + len(x))
        if e > s:
            y[s:e] += x[:e - s]
    y = y[:N]
    sf.write(ziel_wav, y.astype(np.float32), SR, subtype='FLOAT')
    abschn = []
    for k, n_ in zip(takte, nm_):
        t = round(bt[k] / SR, 1)
        if not abschn or abschn[-1]['stil'] != n_:
            abschn.append(dict(ab_s=t, stil=n_ or 'Pause (keine Hi-Hat)'))
    ber['_events'] = [(int(s_), float(d_), a_) for s_, d_, a_ in ev_out]      # fürs MIDI (wird vom Aufrufer entfernt)
    ber.update(stile_im_song=erlaubt, abschnitte=abschn, takte=len(takte), schlaege=len(ev_out),
               bpm=round(60 * SR / float(np.median(q)), 1))
    melde('✔ Hi-Hat-Stil: ' + ', '.join(erlaubt))
    return ber


def ausfuehren_d(drums_wav, teile_dir, ki_plan, muster_json, kit_dir, ziel_wav, melde=print):
    """D: Stil nach Schlägen erkennen, bei halbem, normalem und doppeltem Raster – das beste Raster gewinnt."""
    best = None; alle = {}
    global _TAMB_REGEL
    _TAMB_REGEL = False
    for f in (1.0, 2.0, 0.5, -0.5):
        if f != 1.0 and _TAMB_REGEL and best is not None:
            break          # 4. Dez: mit Tamburin ruhig auf der erkannten Zählzeit (1, 2, 3, 4) – kein doppeltes Raster
        try:
            k = ausfuehren(drums_wav, teile_dir, ki_plan, muster_json, kit_dir, ziel_wav, melde=lambda *a: None,
                           faktor=f, nur_kosten=True)
        except Exception:  # noqa: BLE001
            continue
        nm = min(k, key=k.get); alle[f] = (nm, round(k[nm], 3), sorted(k.items(), key=lambda x: x[1])[:4])
        if best is None or k[nm] < best[1]:
            best = (f, k[nm], nm)
    if best is None:
        raise RuntimeError('kein Hi-Hat-Raster passt (zu wenige Hi-Hat-Schläge erkannt)')
    ber = ausfuehren(drums_wav, teile_dir, ki_plan, muster_json, kit_dir, ziel_wav, melde=melde, faktor=best[0])
    ber['raster_vergleich'] = {str(f): [v[0], v[1]] for f, v in alle.items()}
    ber['raster_kandidaten'] = {str(f): [(n, round(c, 3)) for n, c in v[2]] for f, v in alle.items()}
    return ber


if __name__ == '__main__':
    a = sys.argv[1:]
    hier = os.path.dirname(os.path.abspath(__file__))
    if hier not in sys.path:
        sys.path.insert(0, hier)
    # a: SCHLAGZEUG TEILE KI_PLAN KIT_ORDNER(mit HiHat_Stile_Muster.json) ZIEL.wav [BERICHT.json]
    b = ausfuehren_d(a[0], a[1], a[2], os.path.join(a[3], 'HiHat_Stile_Muster.json'), a[3], a[4])
    b.pop('_events', None)
    if len(a) > 5:
        json.dump(b, open(a[5], 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(b, ensure_ascii=False, indent=1))
