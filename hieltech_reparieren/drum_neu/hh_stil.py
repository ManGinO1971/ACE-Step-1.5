# -*- coding: utf-8 -*-
"""hh_stil.py – Hi-Hat nach Stil (2. Dez 2026, Inhaber).
Die App hört, welcher der 24 eigenen Hi-Hat-Stile (AI_ Acoustic Drums/Hi-Hat/6_Stile, HiHat_Stile_Muster.json) in
jedem Takt gespielt wird, nimmt für den Song die 1–3 Stile, die wirklich vorkommen, und spielt sie durchgehend mit den
eigenen Hi-Hat-Klängen. Aufgehört wird nur dort, wo im Original wirklich keine Hi-Hat ist (mindestens ein Takt ohne
Hi-Hat in Trennung UND KI). Timing: Raster des Songs, jeder Schlag rastet auf einen echten Original-Anschlag ein,
wenn einer in der Nähe liegt.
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


def _klang(kit_dir, name):
    x, sr = sf.read(os.path.join(kit_dir, name), always_2d=True)
    if sr != SR:
        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR).T
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
    a = np.abs(x.mean(1)); st = max(0, int(np.argmax(a > a.max() * .1)) - 30)
    x = x[st:]
    return x / (np.abs(x).max() + 1e-9)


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
                       F={k: float(np.median(v)) for k, v in F.items()})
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


def ausfuehren(drums_wav, teile_dir, ki_plan, muster_json, kit_dir, ziel_wav, melde=print):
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
        if sl == SLOTS:
            i += 1; sl = 0
            if i >= nb:
                continue
        if abs(ph * SLOTS - round(ph * SLOTS)) > 0.45:
            continue
        S[i, sl] = 1; TR[(i, sl)] = int(o)
        if offen(o):
            Oo[i, sl] = 1
    V = vorlagen(json.load(open(muster_json)))
    namen = list(V)

    # Vergleich Schlag für Schlag (nicht Kästchen für Kästchen): je Viertel die Stellen der Song-Schläge gegen die
    # Stellen des Stils. Ein Song-Schlag, den der Stil nicht hat, kostet 1; ein Stil-Schlag, den der Song nicht hat,
    # kostet weniger (leise Schläge hört auch die KI nicht immer: laut 0,6, leise 0,25); offen/zu falsch 0,3.
    for nm in namen:
        evs = []
        for (bb, sl), art in V[nm]['A'].items():
            if V[nm]['G'][bb, sl] >= 0.5:
                evs.append((bb, V[nm]['F'][(bb, sl)] % 1.0, V[nm]['P'][(bb, sl)], art in OFFEN))
        V[nm]['ev'] = evs
    # Lautstärke je Song-Schlag (Hi-Hat-Spur), bezogen auf die lauten Schläge des Songs → Betonung vergleichen
    _lv = {k_: 20 * np.log10(np.abs(H[int(o):int(o) + 1500]).max() + 1e-9) for k_, o in TR.items()}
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
                if j is not None and frei[j] and abs(sev[j][0] - fr) <= TOL:
                    frei[j] = False
                    c += 3 * abs(sev[j][0] - fr)             # genaue Lage: gerade 16tel ≠ Swing ≠ Triole
                    c += min(0.3, 0.025 * abs(sev[j][2] - lv))  # Betonung (laut/leise) wie im Stil
                    if sev[j][1] != op:
                        c += 0.3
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
    summe = {nm: float(DM[nm][aktiv].sum()) for nm in namen}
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
    # spielen
    kl = {a: [_klang(kit_dir, n) for n in v] for a, v in KLAENGE.items()}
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
                t = bt[i] + (Vn['F'][key] % 1.0) * q[i]
                if (i, sl) in TR and abs(TR[(i, sl)] - t) < .03 * SR:
                    t = TR[(i, sl)]                     # auf den echten Anschlag einrasten (Spielgefühl)
                ev_out.append((int(t), Vn['P'][key], Vn['A'][key]))
    ev_out.sort()
    zl = {}
    for j, (s, db, art) in enumerate(ev_out):
        pool = kl[art]; x = pool[zl.get(art, 0) % len(pool)] * 10 ** ((db - 6) / 20); zl[art] = zl.get(art, 0) + 1
        if art in OFFEN and j + 1 < len(ev_out):
            n_ = ev_out[j + 1][0] - s + int(.01 * SR); x = x[:max(1, n_)].copy(); f_ = min(int(.012 * SR), len(x))
            x[-f_:] *= np.linspace(1, 0, f_)[:, None]
        e = min(len(y), s + len(x)); y[s:e] += x[:e - s]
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


if __name__ == '__main__':
    a = sys.argv[1:]
    hier = os.path.dirname(os.path.abspath(__file__))
    if hier not in sys.path:
        sys.path.insert(0, hier)
    # a: SCHLAGZEUG TEILE KI_PLAN KIT_ORDNER(mit HiHat_Stile_Muster.json) ZIEL.wav [BERICHT.json]
    b = ausfuehren(a[0], a[1], a[2], os.path.join(a[3], 'HiHat_Stile_Muster.json'), a[3], a[4])
    b.pop('_events', None)
    if len(a) > 5:
        json.dump(b, open(a[5], 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(b, ensure_ascii=False, indent=1))
