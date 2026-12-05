"""kit_paket.py – Schlagzeug neu aus dem eigenen Akustik-Set (AI_ Acoustic Drums), gesteuert vom KI-Plan.
2. Dez 2026 („gut, bauen“ nach Hörtest Yard Man Teil 1 + Concrete Babylon Cry). Regeln wie paket_v3 (Inhaber 1.–2. Dez):
EIN Schlagzeug je Song (eine Kick, Grund-Snare oder Rim, evtl. hohe Snare, ein Tom-Satz, Hi-Hat-Rollen, Becken),
Element nach Art wählen, dann EQ + leicht stimmen; Timing je Schlag aus dem Original; Lautstärke je Element.
KI-Plan (ki_plan.json aus ki_plan.py): ADTOF (fertig trainiert, echte Schlagzeug-Aufnahmen) hört getrennte Spur UND
ganzen Song → nur was die KI hört, wird gespielt, Schläge die die Trennung verloren hat, werden ergänzt; CLAP
(fertig trainiert) unterscheidet Toms von Handtrommeln. Lautheit wie der ganze Original-Song (LAUT_SONG).
Aufruf: kit_paket.py SCHLAGZEUG.wav TEILE_ORDNER KIT_ORDNER ZIEL   (Umgebung: KI_PLAN=plan.json, LAUT_SONG=song)
Schreibt ZIEL/spuren/*.wav, ZIEL/gespielt.json (fürs MIDI), ZIEL/bericht.json."""
import sys, os, json, glob
import numpy as np, soundfile as sf, librosa, scipy.signal as sg
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lautheit_bs1770 as pyln   # 2. Dez 2026: eigene LUFS-Messung statt pyloudnorm (fehlte in der App → Absturz)
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

SR = 44100
orig_p, teile, kit_dir, ziel = sys.argv[1:5]
os.makedirs(os.path.join(ziel, 'spuren'), exist_ok=True)


def lese(p):
    x, sr = sf.read(p, always_2d=True)
    if sr != SR:
        x = librosa.resample(x.T, orig_sr=sr, target_sr=SR).T
    return (np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]).astype(np.float64)


O = lese(orig_p); N = len(O)
def teil(t):
    x = lese(os.path.join(teile, t + '.flac')).mean(1)[:N]; return np.pad(x, (0, N - len(x)))
M = {t: teil(t) for t in ('kick', 'snare', 'toms', 'hihat', 'crash', 'ride')}
M['becken'] = M['crash'] + M['ride']
DAT = {os.path.basename(p): p for p in glob.glob(os.path.join(kit_dir, '*.wav'))}
ber = {}
# ================================================= KI-Plan (2. Dez 2026): fertig trainierte Modelle entscheiden, WAS gespielt wird
# ADTOF (auf echte Schlagzeug-Aufnahmen trainiert) hört Schlag für Schlag Kick/Snare/Hi-Hat/Toms/Becken;
# CLAP ist der Wächter Toms gegen Handtrommeln. Ohne KI_PLAN läuft alles wie vorher.
KI = None
if os.environ.get('KI_PLAN') and os.path.isfile(os.environ['KI_PLAN']):
    _j = json.load(open(os.environ['KI_PLAN']))
    def _eins(v):
        o = []
        for x in sorted(v):
            if not o or x - o[-1] > .03 * SR:
                o.append(x)
        return np.array(o)
    KI = {k: _eins(int(t * SR) for t in _j['adtof'].get(k, [])) for k in ('kick', 'snare', 'hihat', 'toms', 'becken')}
    _cl = _j.get('clap') or {}
    if _cl.get('t'):
        _tc = np.array(_cl['t']) * SR; _ct = np.array(_cl['toms']); _ch = np.array(_cl['hand'])
        KI_TOM_OK = lambda p: float(np.interp(p, _tc, _ct)) > float(np.interp(p, _tc, _ch)) + 0.03   # klar Tom, nicht Handtrommel
    else:
        KI_TOM_OK = lambda p: True
    ber['ki_plan'] = {k: int(len(v)) for k, v in KI.items()}
def ki(art, p, tol=.04):
    v = KI[art]; return bool(len(v)) and np.min(np.abs(v - p)) <= tol * SR
def ki_ergaenzen(art, H, x):
    # Schläge, die die KI hört, die Trennung aber verloren hat: an der KI-Stelle den stärksten Ausschlag der Teilspur nehmen
    if KI is None:
        return H, 0
    hp = np.array([h[0] for h in H]); neu = []
    for a in KI[art]:
        if len(hp) and np.min(np.abs(hp - a)) <= .04 * SR:
            continue
        lo = max(0, a - int(.03 * SR)); w = x[lo:a + int(.03 * SR)]
        if len(w) < 10:
            continue
        p = lo + int(np.argmax(np.abs(w))); neu.append([p, 20 * np.log10(abs(x[p]) + 1e-9)])
    return sorted(H + neu), len(neu)


def klang(name):
    x = lese(DAT[name]); m = x.mean(1); a = np.abs(m); st = max(0, int(np.argmax(a > a.max() * 0.1)) - 44)
    x = x[st:]; m = x.mean(1); pk = int(np.argmax(np.abs(m[:int(.05 * SR)])))
    e = maximum_filter1d(np.abs(m[:pk + 1]), 44); z = np.flatnonzero(e >= .25 * abs(m[pk]))
    return dict(name=name, x=x, an=int(z[0]) if len(z) else pk, pk=pk)


def anschlag(x, p):
    a = max(0, p - int(.03 * SR)); e = maximum_filter1d(np.abs(x[a:p + 1]), 44)
    z = np.flatnonzero(e >= .25 * abs(x[p])); return a + int(z[0]) if len(z) else p


def schlaege(x, unter, d=.04):
    on = librosa.onset.onset_detect(y=x, sr=SR, hop_length=128, units='samples', backtrack=True, delta=d)
    top = 20 * np.log10(np.abs(x).max() + 1e-9); H = []
    for s in on:
        p = s + int(np.argmax(np.abs(x[s:s + int(.04 * SR)]))); lv = 20 * np.log10(abs(x[p]) + 1e-9)
        if lv > top - unter and (not H or p - H[-1][0] > int(.025 * SR)):
            H.append([p, lv])
    return H


def ton(x, p, lo=45, hi=1500, a=.02, b=.3):
    w = x[p + int(a * SR):p + int(b * SR)]
    if len(w) < 256:
        return 0.0
    F = np.abs(np.fft.rfft(w * np.hanning(len(w)), n=1 << 16)); f = np.fft.rfftfreq(1 << 16, 1 / SR); m = (f > lo) & (f < hi)
    return float(f[m][np.argmax(F[m])])


def leben(lv, med, anteil=0.3, grenze=4.0):
    return float(np.clip((lv - med) * anteil, -grenze, grenze))


SP = {}; ORT = {}; GESP = []   # GESP: (spur, einsatz, gain_db, klang, zusatz) fürs MIDI   # Spur → Liste (Original-Stelle) für den EQ-Vergleich
def legen(spur, d, an, gain_db, ende=None, quelle=None, p=None):
    x = d['x'] * 10 ** (gain_db / 20); st = an - d['an']
    if st < 0:
        x = x[-st:]; st = 0
    L = min(len(x), N - st)
    if ende is not None:
        L = min(L, max(int(.03 * SR), ende - st))
    seg = x[:L].copy(); fo = min(int(.015 * SR), L // 3)
    if ende is not None and fo > 0:
        seg[-fo:] *= np.linspace(1, 0, fo)[:, None]
    SP.setdefault(spur, np.zeros((N, 2)))[st:st + L] += seg
    if quelle is not None:
        ORT.setdefault(spur, []).append((quelle, p if p is not None else an))
    GESP.append((spur, int(an), float(gain_db), d['name'], d.get('tom_hz')))


def extern(var):
    # 2. Dez 2026 (Inhaber): Hi-Hat und Becken kommen aus der bewährten Methode (Schlag für Schlag, Hi-Hat-Hörmodell)
    x = lese(os.environ[var])[:N]; return np.pad(x, ((0, N - len(x)), (0, 0)))


def stimmen(d, hz_ziel):
    hz = ton(d['x'].mean(1), d['pk'])
    if hz <= 0 or hz_ziel <= 0:
        return d, 0.0
    ht = float(np.clip(12 * np.log2(hz_ziel / hz), -2, 2))
    if abs(ht) < .3:
        return d, 0.0
    r = 2 ** (ht / 12)
    return dict(d, x=sg.resample_poly(d['x'], 1000, int(round(1000 * r)), axis=0), an=int(d['an'] / r), pk=int(d['pk'] / r)), ht


# ================================================= Kick: EINE Kick, nur die Lautstärke folgt dem Original
# 3. Dez 2026 (Inhaber): immer Kick_tief_rund_220ms_AI_3001-1; mehrere Schläge kurz hintereinander → die folgenden
# mit Kick_tief_dunkel_215ms_AI_3001-2; Lautstärke je Schlag maßvoll wie im Original (±3 dB, aus dem ganzen
# Schlagzeug), kein EQ an die KI-Spur, Timing-Selbstprüfung (kick_neu.py)
if KI is not None and len(KI['kick']):
    import kick_neu
    _tmp_, _bt_ = librosa.beat.beat_track(y=O.mean(1), sr=SR, units='samples', start_bpm=80)
    _vs_ = float(np.median(np.diff(_bt_))) / SR if len(_bt_) > 4 else 0.75
    _ky, _kg, ber['kick'] = kick_neu.spur(O.mean(1), [p / SR for p in KI['kick']], _vs_, kit_dir, N)
    SP['01_Kick'] = _ky
    for _an, _g, _nm in _kg:
        GESP.append(('01_Kick', int(_an), float(_g), _nm, None))
    kp = np.array([a_ for a_, _, _ in _kg])
else:
    KH = schlaege(M['kick'], 30)
    kmed = np.median([l for _, l in KH] or [0])
    KICK = klang('Kick_tief_rund_220ms_AI_3001-1.wav')
    for j, (p, lv) in enumerate(KH):
        legen('01_Kick', KICK, anschlag(M['kick'], p), -1.1 + leben(lv, kmed, 1.0, 12), KH[j + 1][0] if j + 1 < len(KH) else None, 'kick', p)
    kp = np.array([p for p, _ in KH])
    ber['kick'] = dict(klang=KICK['name'], schlaege=len(KH))

# Takt: Viertel aus der Beat-Erkennung der ganzen Spur, Kick als Bezug
tempo, bt = librosa.beat.beat_track(y=O.mean(1), sr=SR, units='samples', start_bpm=80)
bt = np.asarray(bt); q = float(np.median(np.diff(bt))) if len(bt) > 4 else SR * .75
ber['takt'] = dict(viertel_s=round(q / SR, 3), bpm=round(60 * SR / q, 1))
# Aufbau des Songs (Intro/Strophe/Refrain/Bridge): Abschnitts-Übergänge aus der ganzen Spur, auf Takte gelegt
def aufbau():
    y = O.mean(1); hop = 512
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=hop)
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=SR, hop_length=hop)[:24]
    fr = librosa.samples_to_frames(bt, hop_length=hop); fr = fr[fr < mf.shape[1]]
    if len(fr) < 16:
        return []
    F = np.vstack([librosa.util.sync(mf, fr), librosa.util.sync(tg, fr)])
    F = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9)
    k = int(np.clip(N / SR / 18, 2, 12))
    gr = librosa.segment.agglomerative(F, k)
    return sorted(set(int(bt[min(len(bt) - 1, g)]) for g in gr if g > 0))
GRENZEN = aufbau()
ber['aufbau_uebergaenge_s'] = [round(g / SR, 1) for g in GRENZEN]
def nah_grenze(p, takte=1.0):
    return any(abs(p - g) <= takte * 4 * q for g in GRENZEN)
def band(x, lo, hi):
    return sg.sosfiltfilt(sg.butter(4, [lo, min(hi, SR / 2 - 100)], 'band', fs=SR, output='sos'), x)
O_MONO = O.mean(1)
def anstieg(y, p, vor=.04, nach=.06):
    a = np.sqrt(np.mean(y[max(0, p - int(vor * SR)):max(1, p - int(.005 * SR))] ** 2)) + 1e-9
    b = np.sqrt(np.mean(y[p:p + int(nach * SR)] ** 2)) + 1e-12
    return float(20 * np.log10(b / a))


def phase8(p):      # 0 = auf dem Viertel, 0.5 = Achtel dazwischen (Swing erlaubt)
    j = np.searchsorted(bt, p + int(.06 * q)) - 1
    if j < 0 or j >= len(bt) - 1:
        return None
    ph = (p - bt[j]) / (bt[j + 1] - bt[j])
    return 0.0 if ph < .3 or ph > .8 else 0.5

# ================================================= Snare-Spur: Grundschlag (Rim nur wenn vorhanden), Fills, hohe Snare
SH = schlaege(M['snare'], 32); top = max([l for _, l in SH] or [-100])
SH = [h for h in SH if not (len(kp) and np.min(np.abs(kp - h[0])) < .012 * SR and h[1] < top - 20)]
def kessel(x, p):
    w = x[p:p + int(.15 * SR)]; F = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2; f = np.fft.rfftfreq(len(w), 1 / SR)
    return 10 * np.log10(F[(f > 150) & (f < 350)].sum() / (F[(f > 1000) & (f < 5000)].sum() + 1e-20) + 1e-20)
if KI is not None:
    SH = [h for h in SH if ki('snare', h[0])]
    SH, ber['snare_von_ki_ergaenzt'] = ki_ergaenzen('snare', SH, M['snare'])
info = [dict(p=p, lv=lv, kes=kessel(M['snare'], p), hz=ton(M['snare'], p, 150, 1500, .01, .12),
             kick=bool(len(kp) and np.min(np.abs(kp - p)) < .05 * SR)) for p, lv in SH]
# Grundschlag = die regelmäßigen Schläge (mit der Kick bei One Drop, sonst auf den Backbeats); Rim, wenn ihr Klang kaum Kessel hat
# Art je Schlag über Klangvergleich mit den eigenen Klängen (Rim / hohe Snare / volle Snare) – bewährt in Vorlage 2
mel_s = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=32, fmin=30, fmax=16000)
def farbe_s(x, p):
    w = x[max(0, p - 130):p + 2048 - 130]; w = np.pad(w, (0, 2048 - len(w)))
    F = 10 * np.log10(mel_s @ (np.abs(np.fft.rfft(w * np.hanning(2048))) ** 2) + 1e-12); return F - F.mean()
_R = klang('Rim_CrossStick_180ms_AI_3002-4.wav'); _H = klang('Snare_hoch_lang_450ms_AI_3004-3.wav'); _V = klang('Snare_normal_315ms_AI_3003-7.wav')
KF = {k: farbe_s(d['x'].mean(1), d['an'] + 130) for k, d in (('rim', _R), ('hoch', _H), ('voll', _V))}
for i in info:
    F = farbe_s(M['snare'], anschlag(M['snare'], i['p']) + 130); a_ = {k: np.sqrt(np.mean((F - f) ** 2)) for k, f in KF.items()}
    k = min(a_, key=a_.get)
    if k != 'rim' and a_[k] > a_['rim'] * (0.85 if k == 'hoch' else 0.92):   # hoch nur bei klarem Abstand zum Rim
        k = 'rim'
    i['kl'] = k
grund = [i for i in info if i['kick']] or info
rim_song = np.mean([i['kl'] == 'rim' for i in grund]) >= 0.5
ber['snare_grund'] = dict(rim=bool(rim_song), anteil_rim_an_kick=round(float(np.mean([i['kl'] == 'rim' for i in grund])), 2))
TP = [p for p, _ in schlaege(M['toms'], 20)]
for k, i in enumerate(info):
    nb = [j for j in info if j is not i and abs(j['p'] - i['p']) < .5 * SR and j['kl'] != 'rim'] + [q_ for q_ in TP if abs(q_ - i['p']) < .5 * SR]
    i['fill'] = len(nb) > 0
    if i['kl'] == 'rim' and rim_song:
        i['art'] = 'grund'
    elif i['kl'] == 'hoch' and (i['fill'] or not rim_song or i['lv'] >= np.median([j['lv'] for j in info]) + 3):
        i['art'] = 'hoch'                        # hohe Snare im Fill oder als klarer Akzent
    elif i['kl'] == 'hoch':
        i['art'] = 'grund'                       # einzeln im Rim-Groove in normaler Lautstärke = Rim
    elif i['kl'] == 'voll' and not i['fill'] and rim_song:
        i['art'] = 'hoch' if i['lv'] >= np.median([j['lv'] for j in info]) + 3 else 'grund'   # nur ein echter Akzent
    else:
        i['art'] = 'fill' if i['fill'] or not rim_song else 'grund'
for k in range(len(info) - 1, 0, -1):          # Auftakt vor hohem Lauf
    if info[k]['art'] == 'hoch':
        for j in range(k - 1, -1, -1):
            if info[j]['art'] == 'fill' and info[k]['p'] - info[j]['p'] < .25 * SR:
                info[j]['art'] = 'hoch'
            else:
                break
for k, i in enumerate(info):                   # letzter Fill-Schlag direkt vor der Kick
    if i['art'] == 'fill' and any(0 < q_ - i['p'] < .2 * SR for q_ in kp) and not any(0 < j['p'] - i['p'] < .2 * SR for j in info):
        i['art'] = 'hoch'
GRUND = klang('Rim_CrossStick_180ms_AI_3002-4.wav') if rim_song else klang('Snare_normal_stark_175ms_AI_3003-1.wav')
HOCH = klang('Snare_hoch_lang_450ms_AI_3004-3.wav')
RR = [klang('Snare_normal_stark_175ms_AI_3003-1.wav'), klang('Snare_normal_215ms_AI_3003-6.wav'), klang('Snare_normal_385ms_AI_3003-8.wav')]
gmed = np.median([i['lv'] for i in info if i['art'] == 'grund'] or [top]); fmed = np.median([i['lv'] for i in info if i['art'] != 'grund'] or [top])
rr = 0; letzt = -10 ** 9; zahl = {}
ber['snare_an_ki'] = 0
_AN = [anschlag(M['snare'], j['p']) for j in info]
# 5. Dez 2026 (Inhaber: „manche Rims ohne Kick einen kleinen Tick spät“): Rim/Snare, die NICHT mit der Kick kommen, lagen
# im Median 6 ms, ein Drittel 8–22 ms hinter dem Raster der Kick (mit Kick: 1 ms). Raster = Achtel aus den Kick-Schlägen
# (lokal ±4 s), Unterteilung gerade (16tel) oder Triole – was zum Song passt. Ab 6 ms auf das Raster, ein Rest von 30 %
# (max. ±4 ms) bleibt lebendig – wie die Snare-Straffung in Schlag für Schlag. Über 25 ms (Fills, Flams) bleibt alles.
_U = float(q)                                  # Raster-Einheit 0,3–0,6 s (Beat-Erkennung liefert oft das Doppelte/Halbe)
while _U < .3 * SR:
    _U *= 2
while _U > .6 * SR:
    _U /= 2
def _raster(p, teil):
    k = kp[np.abs(kp - p) < 4 * SR]
    if len(k) < 6:
        return None
    n_ = np.round((k - k[0]) / _U); e_, o_ = np.linalg.lstsq(np.vstack([n_, np.ones_like(n_)]).T, k.astype(float), rcond=None)[0]
    if not (.8 * _U < e_ < 1.25 * _U):
        return None
    return o_ + np.round((p - o_) / e_ * teil) * e_ / teil
_TEIL = None
if len(kp) >= 8:
    _frei = [a_ for a_, j in zip(_AN, info) if not j['kick']]
    _gt = {}
    for _t in (2, 3):
        _d = [abs(a_ - g_) / SR * 1000 for a_ in _frei for g_ in [_raster(a_, _t)] if g_ is not None]
        if len(_d) >= 8:
            _gt[_t] = float(np.median(_d))
    # gerade oder Triole: die passende Teilung liegt klar näher (Mama Afrika: Triole 7 ms gegen gerade 73 ms)
    if len(_gt) == 2 and min(_gt.values()) < 15 and min(_gt.values()) < .5 * max(_gt.values()):
        _TEIL = min(_gt, key=_gt.get)
ber['snare_raster'] = dict(teil={2: 'gerade', 3: 'triole'}.get(_TEIL, 'aus'), gestrafft=0)
_FERTIG = []
for _ii, i in enumerate(info):
    an = _AN[_ii]
    # 5. Dez 2026 (Inhaber, Mama Afrika Teil 2: „Rim stellenweise nicht im Takt“): liegt der Schlag 20–80 ms neben einem
    # Snare-Schlag der KI, kommt er genau auf die KI-Zeit. Gemessen: die KI trifft das Original auf ±10 ms; daneben lagen
    # leise Schläge, bei denen die Snare-Teilspur kaum Signal hat (bis 60 ms zu früh an Vorgeräusch/vorigen Schlag gelegt).
    if KI is not None and len(KI['snare']):
        _k = int(KI['snare'][int(np.argmin(np.abs(KI['snare'] - an)))])
        # nur, wenn dort nicht schon ein anderer Schlag liegt (sonst zwei Schläge übereinander, z. B. Rim + Snare)
        if .02 * SR < abs(_k - an) <= .08 * SR and not any(abs(_AN[j] - _k) <= .015 * SR for j in range(len(info)) if j != _ii):
            an = _k; _AN[_ii] = an; ber['snare_an_ki'] += 1
    if _TEIL and not i['kick']:
        _g = _raster(an, _TEIL)
        if _g is not None and .006 * SR < abs(an - _g) <= .025 * SR:
            an = int(round(_g + np.clip(.3 * (an - _g), -.004 * SR, .004 * SR))); ber['snare_raster']['gestrafft'] += 1
    _FERTIG.append(int(an))
# 5. Dez 2026 (Test Mama Afrika Teil 2): (1) Rim/Snare bis 30 ms neben einer Kick kommt genau auf die Kick (sonst klingt es
# wie ein Doppelschlag – wie „Snare auf Kick“ in Schlag für Schlag); (2) zwei Rim/Snare-Schläge in 30 ms sind EIN Schlag –
# der lautere bleibt (z. B. 0:24,00 Snare + 0:24,02 leiser Rim = Flam, den das Original nicht hat).
ber['snare_auf_kick'] = 0; ber['snare_doppel_weg'] = 0
for _ii in range(len(info)):
    if len(kp):
        _kk = int(kp[int(np.argmin(np.abs(kp - _FERTIG[_ii])))])
        if 0 < abs(_kk - _FERTIG[_ii]) <= .03 * SR:
            _FERTIG[_ii] = _kk; ber['snare_auf_kick'] += 1
_WEG = set()
for _ii in range(len(info)):
    for _jj in range(_ii + 1, len(info)):
        if _ii in _WEG or _jj in _WEG or abs(_FERTIG[_ii] - _FERTIG[_jj]) > .03 * SR:
            continue
        _WEG.add(_jj if info[_ii]['lv'] >= info[_jj]['lv'] else _ii); ber['snare_doppel_weg'] += 1
for _ii, i in enumerate(info):
    if _ii in _WEG:
        continue
    an = _FERTIG[_ii]
    if i['art'] == 'grund':
        legen('04_Rim' if rim_song else '02_Snare', GRUND, an, (-14.8 if rim_song else -2.0) + leben(i['lv'], gmed), None, 'snare', i['p'])
    elif i['art'] == 'hoch':
        legen('03_Snare_hoch', HOCH, an, (-1.0 if i['fill'] else -10.3) + leben(i['lv'], fmed), None, 'snare', i['p'])
    else:
        if i['p'] - letzt > .6 * SR:
            rr = 0
        legen('02_Snare', RR[rr % 3], an, [-0.1, -0.2, -0.2][rr % 3] + leben(i['lv'], fmed), None, 'snare', i['p']); rr += 1; letzt = i['p']
    zahl[i['art']] = zahl.get(i['art'], 0) + 1
ber['snare'] = zahl

# ================================================= Toms: EIN Satz normaler Toms (Toms_1: 86/99/114/138 Hz), nach Tonhöhe sortiert
if not os.environ.get('EXTERN_TOMS'):
    TSET = sorted([klang(n) for n in ('Tom_tief-Stand_laut_74Hz_lang_Neu_2205-6.1.wav', 'Tom_tief-Stand_86Hz_lang_AI_3005-4.wav', 'Tom_mittel_99Hz_lang_AI_3005-5.wav',
                                      'Tom_mittel_114Hz_lang_AI_3005-6.wav', 'Tom_hoch_138Hz_lang_AI_3005-7.wav')],
                  key=lambda d: ton(d['x'].mean(1), d['pk']))
    TH = schlaege(M['toms'], 32); ttop = max([l for _, l in TH] or [0])
    T_BODEN = 20 * np.log10(np.abs(O).max() + 1e-9) - 26   # darunter nur mit sehr klarem Anstieg im Original
    # Kick-Übersprechen: tiefer Ton (< 100 Hz) genau auf einer Kick = die Kick selbst (ein Schlagzeug hat EINE Kick)
    TH = [h for h in TH if not ((len(kp) and np.min(np.abs(kp - h[0])) < .015 * SR) and (ton(M['toms'], h[0], 50, 400) < 100 or h[1] < ttop - 18))]
    TH = [h for h in TH if not (h[1] < ttop - 18 and any(abs(i['p'] - h[0]) < .015 * SR for i in info))]
    # Gegenprobe: eine echte Tom lässt das Original in ihrem Tonbereich deutlich ansteigen; leise Reste der Trennung nicht.
    SPP = [i['p'] for i in info]
    def echte_tom(p, lv):
        hz = ton(M['toms'], p, 50, 400); y = band(O_MONO[max(0, p - SR):p + SR], max(40, hz * .7), hz * 1.6)
        r = anstieg(y, min(p, SR)); auf = (len(kp) and np.min(np.abs(kp - p)) < .03 * SR) or any(abs(q_ - p) < .03 * SR for q_ in SPP)
        if auf:
            return r >= 12 and lv >= ttop - 6
        if r >= 12:
            return True                               # im Original klar hörbar – auch wenn die Trennspur leise ist
        if lv < T_BODEN:
            return False                              # leise Reste der Trennung
        return r >= 8 or (r >= 5 and nah_grenze(p)) or lv >= ttop - 12      # sehr kräftig in der Tom-Spur (schnelle Folgen klingen ineinander)
    vorher = len(TH); TH = [h for h in TH if echte_tom(*h)]
    if KI is not None:
        TH = [h for h in TH if ki('toms', h[0]) and KI_TOM_OK(h[0])]
    ber['toms_reste_verworfen'] = vorher - len(TH)
    hzs = [ton(M['toms'], p, 50, 400) for p, _ in TH]
    tz = []
    if TH:
        # verschiedene Trommeln im Song = Tonhöhen-Gruppen (Abstand > 1,5 HT); tiefste Gruppe → tiefste Tom usw.
        gr = []
        for h in sorted(set(round(12 * np.log2(max(z, 40) / 55)) for z in hzs)):
            if not gr or h - gr[-1][-1] > 1.5:
                gr.append([h])
            else:
                gr[-1].append(h)
        n_ = len(gr); wahl_ = [TSET[min(len(TSET) - 1, int(round(k * (len(TSET) - 1) / max(1, n_ - 1))) if n_ > 1 else 2)] for k in range(n_)]
        zur = {}
        for k, g in enumerate(gr):
            for h in g:
                zur[h] = (k, float(55 * 2 ** (np.mean(g) / 12)))
        for (p, lv), z in zip(TH, hzs):
            k, hz_g = zur[round(12 * np.log2(max(z, 40) / 55))]
            d, ht = stimmen(wahl_[k], hz_g); d = dict(d, tom_hz=hz_g); tz.append((p, lv, k, d, ht))
    for j, (p, lv, k, d, ht) in enumerate(tz):
        nxt = [q_ for q_, _, k2, _, _ in tz[j + 1:] if k2 == k]
        g_t = leben(lv, ttop, 0.3, 3) if lv >= ttop - 12 else lv - ttop
        legen('05_Toms', d, anschlag(M['toms'], p), g_t, nxt[0] if nxt else None, 'toms', p)
    ber['toms'] = [dict(t=round(p / SR, 2), trommel=d['name'].split('_AI')[0], gestimmt_ht=round(ht, 1)) for p, lv, k, d, ht in tz]

else:
    SP['05_Toms'] = extern('EXTERN_TOMS'); ber['toms'] = 'bewährte Methode (Toms wie vor den KI-Modellen)'

# ================================================= Hi-Hat: Rollen
if not os.environ.get('EXTERN_HIHAT'):
    HHn = schlaege(M['hihat'], 32); htop = max([l for _, l in HHn] or [-100])
    HHn = [h for h in HHn if not (len(kp) and np.min(np.abs(kp - h[0])) < .010 * SR and h[1] < htop - 22)]
    if KI is not None:     # Hi-Hat nur, wo die KI eine Hi-Hat hört (leise Zwischenschläge: Hi-Hat innerhalb eines Viertels)
        HHn = [h for h in HHn if ki('hihat', h[0]) or ki('hihat', h[0], q / SR)]
        HHn, ber['hihat_von_ki_ergaenzt'] = ki_ergaenzen('hihat', HHn, M['hihat'])
    LAUT = [klang('HiHat_zu_leise_140ms_Nr0426-195.wav'), klang('HiHat_zu_leise_150ms_Nr0426-145.wav'), klang('HiHat_zu_leise_110ms_Nr0426-143.370.wav')]
    HALB = klang('HiHat_halboffen_mittel_460ms_Nr0426-205.1.wav')
    GH = [klang('HiHat_zu_leise_110ms_Nr0426-143.371.wav'), klang('HiHat_zu_leise_170ms_Nr0426-147.188.wav')]
    def abfall(p, nx):
        if nx - p < int(.1 * SR):
            return None
        a = np.sqrt(np.mean(M['hihat'][p:p + 441] ** 2)); b = np.sqrt(np.mean(M['hihat'][p + int(.08 * SR):p + int(.09 * SR)] ** 2))
        return 20 * np.log10(a / (b + 1e-12) + 1e-12)
    lvl = {0.0: [], 0.5: []}; ab_v = []
    for j, (p, lv) in enumerate(HHn):
        r = phase8(p)
        if r is not None:
            lvl[r].append(lv)
        a = abfall(p, HHn[j + 1][0] if j + 1 < len(HHn) else N)
        if a is not None and r == 0.0:
            ab_v.append(a)
    med = {r: (np.median(v) if v else htop) for r, v in lvl.items()}
    offen_grenze = np.percentile(ab_v, 20) if ab_v else 0     # die am längsten ausklingenden Viertel → halboffen
    zl = {}; v_i = 0; g_i = 0
    for j, (p, lv) in enumerate(HHn):
        r = phase8(p); an = anschlag(M['hihat'], p); ende = HHn[j + 1][0] + int(.01 * SR) if j + 1 < len(HHn) else None
        a = abfall(p, HHn[j + 1][0] if j + 1 < len(HHn) else N)
        laut = lv > (med[0.0] + med[0.5]) / 2
        if laut and a is not None and a <= offen_grenze and a < 16:
            d, g, sp = HALB, -8.5 + leben(lv, med[0.0]), '07_HiHat_halboffen'
        elif laut:
            d, g, sp = LAUT[v_i % 3], -2.7 + leben(lv, med[0.0]), '06_HiHat_zu'; v_i += 1
        else:
            d, g, sp = GH[g_i % 2], 0.0 + leben(lv, med[0.5]), '06_HiHat_zu'; g_i += 1
        legen(sp, d, an, g, ende, 'hihat', p); zl[d['name']] = zl.get(d['name'], 0) + 1
    ber['hihat'] = zl

else:
    SP['06_HiHat'] = extern('EXTERN_HIHAT'); ber['hihat'] = 'bewährte Methode (Hi-Hat-Hörmodell)'

# ================================================= Becken: Crash_voll; China/Splash nur wenn klar näher
if not os.environ.get('EXTERN_BECKEN'):
    BH = schlaege(M['becken'], 26)
    def kurz(p):
        if p + int(.17 * SR) >= N:
            return True                               # zu nah am Dateiende zum Prüfen
        a = 20 * np.log10(np.abs(M['becken'][p:p + int(.01 * SR)]).max() + 1e-9); b = 20 * np.log10(np.abs(M['becken'][p + int(.15 * SR):p + int(.17 * SR)]).max() + 1e-9)
        return a - b > 25
    BH = [h for h in BH if not kurz(h[0])]
    # Becken müssen im Vergleich zum ganzen Schlagzeug laut genug sein (fast leere Becken-Spur = nur Rauschen/Reste)
    DPK = 20 * np.log10(np.abs(O).max() + 1e-9)
    B_BODEN = DPK - 30                                   # gemessen: echte Becken −8 dB, Reste −25 dB unter der Drum-Spitze
    OH = band(O_MONO, 4000, 12000)
    def anst_b(p):
        return anstieg(OH[max(0, p - SR):p + SR], min(p, SR), .05, .08)
    kand = [(p, lv, anst_b(p)) for p, lv in BH]
    # Ein Becken klingt lange: 250–350 ms nach dem Schlag sind die Höhen im Original noch da (Hi-Hat/Rim/Kick-Klick nicht)
    def haelt(p):
        if p + int(.35 * SR) >= N:
            return False
        a = np.sqrt(np.mean(OH[p:p + int(.03 * SR)] ** 2)) + 1e-12; b = np.sqrt(np.mean(OH[p + int(.25 * SR):p + int(.35 * SR)] ** 2)) + 1e-12
        vor = np.sqrt(np.mean(OH[max(0, p - int(.3 * SR)):max(1, p - int(.2 * SR))] ** 2)) + 1e-12
        return 20 * np.log10(a / b) <= 12 and 20 * np.log10(b / vor) >= 4
    def ueber_vorher(p):                               # Höhen 250–350 ms danach gegenüber 200–300 ms davor (Becken klingt weiter)
        if p + int(.35 * SR) >= N:
            return 0.0
        b = np.sqrt(np.mean(OH[p + int(.25 * SR):p + int(.35 * SR)] ** 2)) + 1e-12; vor = np.sqrt(np.mean(OH[max(0, p - int(.3 * SR)):max(1, p - int(.2 * SR))] ** 2)) + 1e-12
        return float(20 * np.log10(b / vor))
    BMh = band(M['becken'], 4000, 12000)
    def haelt_teil(p):                                 # auch die Becken-Spur selbst muss lange klingen (Song-Reste im Drum-Stem)
        if p + int(.35 * SR) >= N:
            return False
        a = np.sqrt(np.mean(BMh[p:p + int(.03 * SR)] ** 2)) + 1e-12; b = np.sqrt(np.mean(BMh[p + int(.25 * SR):p + int(.35 * SR)] ** 2)) + 1e-12
        return 20 * np.log10(a / b) <= 15
    kand = [(p, lv, r) for p, lv, r in kand if (r >= 10 or (r >= 6 and nah_grenze(p)) or ueber_vorher(p) >= 10) and haelt(p) and haelt_teil(p) and lv >= B_BODEN]
    if KI is not None:
        kand = [k_ for k_ in kand if ki('becken', k_[0], .06)]
    BH = []; letzt_b = -10 ** 9
    for p, lv, r in kand:               # kurz hintereinander nur, wenn beide klar da sind
        if p - letzt_b < 4 * q and r < 18:
            continue
        BH.append([p, lv]); letzt_b = p
    ber['becken_kandidaten_echt'] = len(BH)
    CR = klang('Crash_voll_5.3s_AI_3007-5.wav'); CH = klang('China_kurz_1.7s_AI_3006-1.wav'); SPL = klang('Splash_1.3s_AI_3009-1.wav')
    mel = librosa.filters.mel(sr=SR, n_fft=4096, n_mels=32, fmin=200, fmax=16000)
    def farbe(x, p):
        w = x[p:p + 4096]; w = np.pad(w, (0, 4096 - len(w))); F = 10 * np.log10(mel @ (np.abs(np.fft.rfft(w * np.hanning(4096))) ** 2) + 1e-12); return F - F.mean()
    bk = {}
    for p, lv in BH:
        F = farbe(M['becken'], p); a = {k: np.sqrt(np.mean((F - farbe(d['x'].mean(1), d['an'])) ** 2)) for k, d in (('crash', CR), ('china', CH), ('splash', SPL))}
        k = min(a, key=a.get)
        if k != 'crash' and a[k] > a['crash'] * 0.5:       # China/Splash nur, wenn klar anders als Crash
            k = 'crash'
        d, sp = {'crash': (CR, '11_Crash'), 'china': (CH, '12_China'), 'splash': (SPL, '13_Splash')}[k]
        e = M['becken'][p:p + SR]; ende = None
        if len(e) > 1000:
            env = 20 * np.log10(np.array([np.abs(e[i:i + 441]).max() for i in range(0, len(e) - 441, 441)]) + 1e-9)
            z = np.flatnonzero(env < env[0] - 35); ende = p + int(z[0] * 441) if len(z) else None
        legen(sp, d, anschlag(M['becken'], p), 0.0 + (lv - max(l for _, l in BH)), ende, 'becken', p); bk[k] = bk.get(k, 0) + 1
    ber['becken'] = bk

else:
    SP['11_Becken'] = extern('EXTERN_BECKEN'); ber['becken'] = 'bewährte Methode'

# ================================================= EQ-Angleichung je Spur (4 breite Bänder, ±6 dB)
BAND = [(40, 150), (150, 500), (500, 3000), (3000, 14000)]
def spektrum(x, orte):
    S = np.zeros(4097)
    for p in orte[:200]:
        w = x[p:p + 8192]
        if len(w) == 8192:
            S += np.abs(np.fft.rfft(w * np.hanning(8192))) ** 2
    return S
f8 = np.fft.rfftfreq(8192, 1 / SR); eqb = {}
for sp, lst in ORT.items():
    if sp == '01_Kick':                  # 3. Dez 2026: Kick bleibt wie aufgenommen (kein EQ an die KI-Spur)
        continue
    src = lst[0][0]; orte = [p for _, p in lst]
    So = spektrum(M[src], orte); Sn = spektrum(SP[sp].mean(1), orte)
    if So.sum() == 0 or Sn.sum() == 0:
        continue
    gains = []
    tot_o = So[(f8 > 40) & (f8 < 14000)].sum(); tot_n = Sn[(f8 > 40) & (f8 < 14000)].sum()
    for lo, hi in BAND:
        m = (f8 >= lo) & (f8 < hi)
        gains.append(float(np.clip(10 * np.log10((So[m].sum() / tot_o + 1e-12) / (Sn[m].sum() / tot_n + 1e-12)), -6, 6)))
    gains = [g * .7 for g in gains]          # nur 70 % – Trennspuren haben Reste anderer Elemente
    fr = [0, 40, 150, 500, 3000, 14000, SR / 2]; gl = [gains[0], gains[0], gains[1], gains[2], gains[3], gains[3], gains[3]]
    h = sg.firwin2(2049, np.array(fr) / (SR / 2), 10 ** (np.array(gl) / 20))
    SP[sp] = np.stack([sg.fftconvolve(SP[sp][:, c], h, 'same') for c in range(2)], 1)
    eqb[sp] = [round(g, 1) for g in gains]
ber['eq_db_tief_koerper_mitte_hoch'] = eqb

# Hi-Hat/Becken aus der bewährten Methode: ihr Verhältnis zur Kick bleibt genau wie dort (gleicher Faktor wie Kick)
if os.environ.get('EXTERN_KICK') and ('06_HiHat' in SP or '11_Becken' in SP or os.environ.get('EXTERN_TOMS')) and '01_Kick' in SP:
    _kx = extern('EXTERN_KICK'); _f = np.sqrt(np.mean(SP['01_Kick'] ** 2) / (np.mean(_kx ** 2) + 1e-20))
    for _s in ('11_Becken', '05_Toms') if os.environ.get('EXTERN_TOMS') else ('11_Becken',):   # Hi-Hat: unten wie die anderen
        if _s in SP:
            SP[_s] = SP[_s] * _f
    ber['extern_faktor_db'] = round(float(20 * np.log10(_f + 1e-12)), 1)

# ================================================= Lautstärke: feste Studio-Mischung + Kontrolle (3. Dez 2026, Inhaber)
# Wie eine professionelle Studio-Aufnahme akustischer Drums, fertig zum Mischen/Mastern: feste Lautstärken der
# Elemente zueinander (unabhängig von der getrennten KI-Spur und vom Song), kein Begrenzer, Spitze −3 dBFS;
# am Ende jedes Element im fertigen Ergebnis nachmessen und nachregeln (studio_mischung.py).
import studio_mischung
def _gruppe(sp):
    if sp.startswith('01_'): return 'kick'
    if sp.startswith('02_'): return 'snare'
    if sp.startswith('03_'): return 'snare_hoch'
    if sp.startswith('04_'): return 'rim'
    if sp.startswith('05_'): return 'toms'
    if sp[:3] in ('06_', '07_', '08_', '09_', '10_'): return 'hihat'
    return 'becken'
mix, _fertig, _bm = studio_mischung.aufnahme(SP, {k: _gruppe(k) for k in SP})
ber['element_lautstaerke_korrektur_db'] = {g: v['geaendert_db'] for g, v in _bm['mischung'].items()}
ber['lautheit'] = dict(art=_bm['art'], kontrolle=_bm['kontrolle'], kontrolle_ok=_bm['kontrolle_ok'])
sf.write(os.path.join(ziel, 'spuren', '00_Schlagzeug_komplett.wav'), mix, SR, subtype='PCM_24')
for k, v in _fertig.items():
    sf.write(os.path.join(ziel, 'spuren', k + '.wav'), v, SR, subtype='PCM_24')
json.dump(ber, open(os.path.join(ziel, 'bericht.json'), 'w'), ensure_ascii=False, indent=1)
json.dump(GESP, open(os.path.join(ziel, 'gespielt.json'), 'w'))
print(json.dumps(ber, ensure_ascii=False, indent=1))
