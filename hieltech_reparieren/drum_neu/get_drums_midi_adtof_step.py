#!/usr/bin/env python3
"""
get_drums_midi_adtof_step.py — kompletter Schlagzeug-Stem -> EINE MIDI-Datei
(Drums-Kit) mit ECHTER Instrumenten-Erkennung (Kick/Snare/Hihat/Toms/Becken
via ADTOF), fuer HELTECH Stems. Optional zusaetzlich Becken (Ride, per Onset
aus einer eigenen Datei) ergaenzbar.

NUR NOCH EINE DATEI (29. August, auf Nutzerwunsch, vorher ZWEI): dieses
Skript lieferte bis zum 28. August zusaetzlich eine zweite "Percussion"-
Datei (Congas/Percussion/Tambourine/Triangle, per Onset aus den jeweils
eigenen 53er-Stems ergaenzbar). Der Nutzer bekam dadurch Text+MIDI fuer die
"Percussion"-Sammelkategorie vom "Drums"-Knopf, obwohl "Percussion" (wie
Congas/Tambourine/Triangle) laengst einen EIGENEN Knopf in der 53er-Liste
hat (get_drums_midi_step.py ueber get_drum_part_midi/getPercussionPartMidi
in stems_ui.html). Das war doppelt/inkonsistent -- ab jetzt liefert dieses
Skript hier NUR NOCH die Drums-Kit-Datei, "Percussion" (und Congas/
Tambourine/Triangle) kommen ausschliesslich noch vom eigenen Knopf, der
seit derselben Aenderung ebenfalls eine Notenliste mitschreibt (siehe
get_drums_midi_step.py).

WARUM DIESES SKRIPT (statt get_drums_midi_step.py):
get_drums_midi_step.py braucht bereits sauber GETRENNTE Einzel-Teile (Kick als
eigene Datei, Snare als eigene Datei usw.) und ordnet dann pro Datei nur noch
die Zeitpunkte zu. Beim Test mit einem echten Song hat sich gezeigt, dass die
Einzel-Teile aus der 53er-Trennung noch zu viel Uebersprechen voneinander
haben (z.B. Hihat-Muster taucht leise auch im Kick-Stem auf) -- dadurch landen
Noten an falschen Stellen bzw. beim falschen Instrument.

Dieses Skript hier braucht dagegen NUR den EINEN kompletten Schlagzeug-Stem
(die eine Datei mit dem ganzen Kit gemischt, so wie sie z.B. der "Drums"-
Knopf liefert) und erkennt selbst per trainiertem Modell, WELCHES Instrument
gerade getroffen wurde -- genau das Problem, an dem der ganz alte Versuch
(reiner Onset + einfacher Klassifikator, nur ~31% korrekt) gescheitert ist.

Verwendetes Modell: ADTOF (Zehren et al., CRNN, oeffentlich, siehe unten),
mit ~84-87% F-Measure auf Standard-Testdaten (deutlich ueber den alten 31%).
Eigener Testlauf (26./27. August) am "ganzen Schlagzeug"-Stem des Nutzers,
dann vom Nutzer SELBST lokal nachgestellt und in Logic gegen die eigene
Aufnahme geprueft (per Piano Roll): Kick/Snare/Hihat tauchen mit den
korrekten GM-Namen an den erwarteten Positionen auf.

WICHTIG -- LIZENZ: ADTOF steht unter CC BY-NC-SA 4.0 (nicht-kommerziell,
Weitergabe nur unter gleicher Lizenz). Fuer privaten/nicht-kommerziellen
Gebrauch unproblematisch, siehe https://github.com/MZehren/ADTOF

GRENZE VON ADTOF -- WARUM DIE ZUSAETZLICHE OPTION NOETIG IST:
ADTOF ist auf genau 5 Kategorien trainiert: Kick, Snare, Hihat, Toms,
Becken/Crash. Fuer ein zusaetzliches, per Onset erkanntes Ride-Becken aus
einer eigenen, bereits getrennten "becken"-Datei gibt es optional --becken
(gleiche Idee wie in get_drums_midi_step.py: dort reicht Onset-Erkennung,
weil ja schon feststeht, welches Instrument in der Datei ist -- keine
Klassifikation noetig, nur "wann"). Congas/Percussion/Tambourine/Triangle/
Timpani gehoeren NICHT hierher (siehe Docstring-Kopf oben) -- die haben
ihren eigenen Knopf ueber get_drums_midi_step.py.

KICK-NOTE VEREINHEITLICHT AUF GM 36 (28. August, auf Nutzerwunsch):
ADTOF selbst liefert Kick-Treffer intern auf Notennummer 35 (Acoustic Bass
Drum -- auch eine gueltige GM-Konvention). get_drums_midi_step.py nutzt
dagegen 36 (Bass Drum 1) -- und genau das ist auch die Note, auf der
Toontrack EZdrummer 3 seinen Kick GM-kompatibel erwartet (bestaetigt).
Damit beide Skripte UND EZdrummer 3 dieselbe Kick-Note verwenden (nicht
zwei verschiedene, je nachdem welches Skript gerade lief), wird ADTOFs
Kick-Ausgabe direkt nach der Erkennung von 35 auf 36 umgemappt (siehe
get_drums_midi_adtof, gleich nach dem Einlesen der ADTOF-Noten).

EINE AUSGABE-DATEI (Schlagzeug-Kit, siehe Docstring-Kopf oben):
        36 = Bass Drum 1 (Kick)                   [ADTOF, von 35 auf 36 umgemappt]
        38 = Acoustic Snare                       [ADTOF]
        42 = Closed Hi-Hat                        [ADTOF]
        44 = Hihat Fusspedal/Chick (nachklassifiziert) [ADTOF + Klangfarben-Naeherung]
        46 = Open Hi-Hat (nachklassifiziert)      [ADTOF + Ausklingzeit-Naeherung]
        47 = Low-Mid Tom                          [ADTOF]
        49 = Crash Cymbal 1 (Becken, vom Modell)  [ADTOF]
        51 = Ride Cymbal 1 (Becken, per Onset)    [--becken, falls angegeben]
        59 = Ride Cymbal 2 (nachklassifiziert)    [ADTOF + Ausklingzeit-Naeherung]
(Becken kann aus ZWEI Quellen kommen -- 49 von ADTOF direkt aus dem Mix
erkannt, 51 zusaetzlich aus einer eigenen Becken-Datei per Onset, falls
angegeben. Nicht doppelt zaehlen, einfach beide anschauen.)

NOTEN-LEGENDE (27. August, statt automatischer Plugin-Erkennung):
Da jedes Schlagzeug-/Percussion-Plugin (z.B. EZdrummer 3, Toontrack-
Percussion) seine eigene Tastenbelegung hat, versucht dieses Skript NICHT
mehr, die "richtige" Zuordnung zu erraten. Stattdessen wird neben jede
MIDI-Datei automatisch eine gut erklaerte "..._Notenliste.txt" geschrieben
(<name>_Notenliste.txt fuer <name>.mid), die auflistet, welche Notennummer
fuer welches Instrument steht, ob sie in dieser Datei ueberhaupt vorkommt,
und eine Schritt-fuer-Schritt-Anleitung, wie man das in Logic per Hand dem
eigenen Plugin zuordnet (Noten mit gleicher Tonhoehe auswaehlen, senkrecht
auf die richtige Zeile ziehen).

EINRICHTUNG (eigene, komplett isolierte Umgebung -- deutlich groesser als die
bisherigen *_step.py-Umgebungen, da TensorFlow + madmom + einige weitere
Pakete gebraucht werden):
    conda create -n heltech_stems_adtof python=3.10 -y
    conda activate heltech_stems_adtof
    pip install Cython numpy
    git clone https://github.com/MZehren/ADTOF.git
    cd ADTOF
    pip install .
    pip uninstall tensorflow tensorflow-macos keras -y
    pip install "tensorflow==2.15.0"
        # WICHTIG: in EINEM Rutsch neu installieren, NICHT schichtweise --
        # das hat beim eigenen Testlauf zu einem kaputten "cannot import
        # name 'keras' from 'tensorflow'"-Fehler gefuehrt. librosa ist als
        # ADTOF-Abhaengigkeit schon mit dabei, wird auch fuer die optionalen
        # Extra-Instrumente gebraucht.

ECHTE VELOCITY AUS DEM ORIGINAL-AUDIO (27. August, auf Nutzerwunsch):
ADTOF selbst ist auf reine Erkennung trainiert (WELCHES Instrument, WANN) --
die Velocity, die das Modell seinen eigenen MIDI-Noten mitgibt, ist dafuer
nicht der Fokus und darum nicht zuverlaessig aus der echten Schlagstaerke
abgeleitet. Deshalb wird sie hier NICHT einfach uebernommen: nachdem ADTOF
die Zeitpunkte + Instrumente geliefert hat, wird direkt am Original-Stem in
einem kurzen Fenster (40ms) NACH jedem Notenstart die tatsaechliche
RMS-Lautstaerke gemessen -- das folgt der echten Anschlagstaerke sehr genau
(eigener Test bestaetigt, siehe _remeasure_adtof_velocities). Bewusst NICHT
per Onset-Staerke (wie in _detect_onsets/get_drums_midi_step.py) gemessen,
weil die dort genutzte spektrale Onset-Erkennung absichtlich eher
lautstaerke-unabhaengig ist (gut zum reinen ERKENNEN von Treffern, aber
nachweislich ungeeignet als Lautstaerke-Maß). Gemessen wird getrennt pro
Notennummer (Kick fuer sich, Snare fuer sich, Hihat fuer sich usw.), weil
ein kraeftiger Hihat-Schlag akustisch ganz anders "laut" ist als ein
kraeftiger Kick-Schlag. Ergebnis: jedes Instrument bekommt seine eigene,
aus dem echten Sound abgeleitete leise-bis-hart-Bandbreite -- einfacher in
der DAW nachzubearbeiten und klingt beim Abspielen ueber ein Drum-Plugin
realistischer statt platt/gleichfoermig. Das optionale Becken-Extra (per
Onset aus der eigenen Datei) nutzt weiterhin seine eigene, bereits
vorhandene Onset-Staerke-Messung (siehe _add_extra_instrument_notes) -- da
schon feststeht, WELCHES Instrument in der Datei ist, reicht das aus, da
nur noch die Anschlagstaerke grob unterschieden werden muss und keine
zweite Datei mehr geladen werden soll.

TEMPO + HIHAT/BECKEN FEINER (27. August, auf Nutzerwunsch -- "so nah wie
moeglich am Original"):
  - TEMPO: das echte Song-Tempo wird per Beat-Tracking direkt am kompletten
    Schlagzeug-Stem erkannt (die beste verfuegbare Quelle dafuer -- staerker
    als jeder Einzelteil) und ins MIDI eingebettet, statt der festen
    120-BPM-Standardannahme (siehe detect_tempo).
  - HIHAT OFFEN/GESCHLOSSEN + BECKEN CRASH/RIDE: ADTOF kennt nur EINE
    Hihat-Kategorie (GM 42) und EINE Becken-Kategorie (GM 49, siehe oben).
    Nach der Erkennung wird pro Treffer zusaetzlich gemessen, wie lange der
    Klang direkt danach ausklingt (_measure_decay_time) -- laenger
    ausklingende Hihat-Treffer werden zu Open Hi-Hat (GM 46), kuerzer/
    kontrollierter ausklingende Becken-Treffer zu Ride Cymbal 2 (GM 59,
    bewusst NICHT 51 -- das ist schon fuer den optionalen --becken-Onset-
    Zusatz reserviert, siehe oben) umklassifiziert (siehe
    _refine_cymbal_articulation). WICHTIG, ehrlich: das ist eine einfache
    Ausklingzeit-Naeherung, kein trainierter Klassifikator -- ADTOF selbst
    kann diese Unterscheidung gar nicht treffen. Bei Unsicherheit in Logic
    per Gehoer nachpruefen/korrigieren, genau wie bei den anderen bewusst
    groben Stellen dieses Skripts.

HIHAT FUSSPEDAL/CHICK-ERKENNUNG (28. August, auf Nutzerwunsch): Nutzer
bemerkte in Logic/EZdrummer 3, dass die Zeile "Hi-Hat Foot Close" (GM 44,
das Fusspedal-Zuklappen der Hihat-Becken OHNE Stockschlag, kurz "Chick")
in seiner MIDI-Datei nie einen einzigen Treffer bekommt -- weil dieses
Skript bisher jeden nicht als "offen" eingestuften Hihat-Treffer pauschal
auf GM 42 (Stockschlag auf geschlossenes Hihat) schrieb, unabhaengig
davon, ob es akustisch eigentlich ein Fusspedal-Chick war. ADTOF selbst
kennt auch diese Unterscheidung nicht (nur die eine grobe Hihat-Kategorie,
siehe oben). NEUE Nachbearbeitung (_measure_onset_brightness_ratio):
misst unter den noch als "geschlossen" verbliebenen Treffern (nachdem die
Ausklingzeit-Erkennung oben die offenen schon herausgefiltert hat) den
Anteil der Klangenergie oberhalb von HIHAT_PEDAL_BRIGHTNESS_CUTOFF_HZ
(3000 Hz) in einem kurzen Fenster (15ms) direkt nach dem Einsatz -- ein
echter Stockschlag hat einen deutlichen metallischen Transienten mit viel
Hochfrequenz-Energie, ein Fusspedal-Chick (nur das Zusammenklappen der
Becken, kein Stock) klingt spuerbar dumpfer/weicher, mit deutlich weniger
Hochfrequenz-Anteil. Liegt der gemessene Anteil unter
HIHAT_PEDAL_BRIGHTNESS_RATIO_THRESHOLD (12%), wird der Treffer zu GM 44
umklassifiziert.
EHRLICHE GRENZE (WICHTIG, staerker als bei den anderen Naeherungen oben):
das ist eine BRANDNEUE, nur mit selbst erzeugten synthetischen Testsignalen
(heller Rauschimpuls vs. tiefpassgefilterter dumpfer Impuls) verifizierte
Heuristik -- noch NICHT an echtem Schlagzeug-Audio getestet. Ein leiser
oder etwas gedaempft gespielter normaler Stockschlag koennte faelschlich
als Fusspedal-Chick eingestuft werden, und umgekehrt. Bei Unsicherheit
unbedingt in Logic per Gehoer nachpruefen -- falls die Erkennung eher
schadet als hilft, kann man wie gehabt einfach von Hand die betroffenen
GM-44-Noten wieder auf GM 42 zurueckverschieben (siehe "SO ORDNEST DU
MANUELL ZU" in der Notenliste).

NUTZUNG:
    python get_drums_midi_adtof_step.py <kompletter_drums_stem> \\
        <ausgabe_drums.mid> [--becken becken.wav]

--becken kann weggelassen werden, dann enthaelt die Drums-Datei nur die 5
ADTOF-Kategorien (Kick/Snare/Hihat/Toms/Becken-Crash).
Eigenstaendiges Test-Skript, noch nicht in die App-Oberflaeche eingebaut.
"""

import argparse
import os
import sys
import tempfile
from collections import Counter

# --- Onset-Erkennung fuer das optionale Becken-Extra -----------------------
# (identische Logik wie in get_drums_midi_step.py, hier dupliziert damit
# dieses Skript in seiner eigenen, unabhaengigen Umgebung lauffaehig bleibt,
# ohne von einer zweiten Datei/einem zweiten Environment abhaengig zu sein.)

EXTRA_GM_NOTE = {
    "becken": 51,       # Ride Cymbal 1 (zusaetzlich zu ADTOFs eigenem 49er-Becken)
}

# --- Noten-Legende (27. August) ---------------------------------------------
# Statt zu versuchen, automatisch die richtigen Tasten fuer jedes moegliche
# Schlagzeug-/Percussion-Plugin zu erraten (jedes Plugin hat seine eigene
# Tastenbelegung, siehe EZdrummer 3 + Toontrack-Percussion-Plugin des
# Nutzers), schreibt das Skript jetzt zusaetzlich zu jeder MIDI-Datei eine
# einfache Text-Datei mit der genutzten Notennummer je Instrument -- der
# Nutzer ordnet dann in Logic selbst per Hand zu (siehe _write_note_legend).
DRUMS_NOTE_LEGEND = [
    (36, "Kick (Bass Drum)", "von ADTOF direkt im Mix erkannt (intern 35, hier auf GM/EZdrummer-3-Standard 36 umgemappt)"),
    (38, "Snare", "von ADTOF direkt im Mix erkannt"),
    (42, "Hihat (geschlossen, Stockschlag)", "von ADTOF erkannt, per Ausklingzeit als 'geschlossen' eingestuft"),
    (44, "Hihat (Fusspedal/Chick)", "von ADTOF als Hihat erkannt, per Klangfarben-Naeherung (wenig Hochfrequenz-Energie am Einsatz) zu 'Fusspedal-Chick' nachklassifiziert -- NEU und unsicherer als die anderen Naeherungen, bei Unsicherheit per Gehoer pruefen"),
    (46, "Hihat (offen)", "von ADTOF als Hihat erkannt, per Ausklingzeit-Naeherung zu 'offen' nachklassifiziert -- bei Unsicherheit per Gehoer pruefen"),
    (47, "Toms", "von ADTOF direkt im Mix erkannt"),
    (49, "Becken / Crash", "von ADTOF erkannt, per Ausklingzeit als 'Crash' eingestuft"),
    (51, "Becken / Ride (zusaetzlich)", "nur falls --becken angegeben wurde, per Onset aus eigener Datei"),
    (59, "Becken / Ride (aus ADTOF nachklassifiziert)", "von ADTOF als Becken/Crash erkannt, per Ausklingzeit-Naeherung zu 'Ride' nachklassifiziert -- bei Unsicherheit per Gehoer pruefen"),
]


def _write_note_legend(midi_path, legend, track, bpm=None):
    """Schreibt eine gut erklaerte Text-Datei neben die MIDI-Datei: welche
    Notennummer steht fuer welches Instrument, und wie ordnet man das in
    Logic von Hand der eigenen Plugin-Tastenbelegung zu.

    TEMPO-BANNER GANZ AM ANFANG (28. August, auf Nutzerwunsch): das Tempo
    steht -- soweit bekannt -- gut sichtbar in einem umrandeten Kasten ZUERST
    in der Datei, noch vor der eigentlichen Noten-Uebersicht. Grund: der
    Nutzer will das Song-Tempo idealerweise VOR dem ersten Reinziehen der
    MIDI-Datei in Logic kennen, um den Projekttempo-Modus gleich richtig
    einzustellen ("Projekttempo anpassen" statt "Behalten"), statt es erst
    hinterher ueber "Regionstempo auf Projekt anwenden" zu korrigieren
    (siehe auch die neue Tempo-Anzeige in der App-Oberflaeche, stems_ui.html
    -- dieselbe Zahl, nur hier zusaetzlich direkt in der Datei selbst, weil
    man beim Arbeiten in Logic nicht immer zur App zurueckwechseln will)."""
    used_notes = {n.pitch for n in track.notes}
    txt_path = os.path.splitext(midi_path)[0] + "_Notenliste.txt"
    with open(txt_path, "w") as f:
        if bpm is not None:
            tempo_text = f"TEMPO DIESES SONGS: {bpm:.1f} BPM"
            hint_lines = [
                "Vor dem Reinziehen in Logic: Projekttempo-Modus umstellen",
                "(LCD oben, Klick auf \"Behalten\") -> \"Projekttempo anpassen\".",
                "Falls schon reingezogen: Rechtsklick auf die MIDI-Region ->",
                "Tempo -> \"Regionstempo auf Projekt anwenden\".",
            ]
            box_width = max([len(tempo_text)] + [len(h) for h in hint_lines]) + 8
            f.write("#" * box_width + "\n")
            f.write("#" + " " * (box_width - 2) + "#\n")
            f.write("#  " + tempo_text.center(box_width - 6) + "  #\n")
            f.write("#" + " " * (box_width - 2) + "#\n")
            for hint in hint_lines:
                f.write("#  " + hint.ljust(box_width - 6) + "  #\n")
            f.write("#" + " " * (box_width - 2) + "#\n")
            f.write("#" * box_width + "\n\n")
        f.write(f"NOTEN-UEBERSICHT fuer {os.path.basename(midi_path)}\n")
        f.write("=" * 70 + "\n")
        f.write(
            "Erklaert, welche Notennummer fuer welches Instrument steht --\n"
            "gedacht fuer die manuelle Zuordnung in Logic, falls dein\n"
            "Schlagzeug-/Percussion-Plugin andere Tasten benutzt (z.B. bei\n"
            "EZdrummer 3 oder einem Toontrack-Percussion-Plugin ueblich).\n\n"
        )
        f.write(f"{'Note':<6} {'Instrument':<32} {'In dieser Datei?':<22} Herkunft\n")
        f.write("-" * 100 + "\n")
        for note_num, name, herkunft in legend:
            vorhanden = "ja" if note_num in used_notes else "nein (keine Treffer)"
            f.write(f"{note_num:<6} {name:<32} {vorhanden:<22} {herkunft}\n")
        f.write(
            "\nSO ORDNEST DU MANUELL ZU (falls dein Plugin andere Tasten benutzt):\n"
            "1. Diese MIDI-Datei in Logic auf einer Spur mit deinem Plugin oeffnen.\n"
            "2. In der Piano Roll auf EINE Note mit einer Notennummer aus der Liste\n"
            "   oben klicken.\n"
            "3. Menue \"Bearbeiten\" -> \"Auswaehlen\" -> \"Gleiche Tonhoehe\" waehlen\n"
            "   (waehlt automatisch ALLE Noten mit genau dieser Notennummer in der\n"
            "   ganzen Datei aus, nicht nur die eine).\n"
            "4. Diese Auswahl SENKRECHT (nur hoch/runter, nicht seitlich verschieben)\n"
            "   auf die Zeile ziehen, die bei deinem Plugin wirklich zu diesem\n"
            "   Instrument gehoert.\n"
            "5. Schritt 2-4 fuer jede weitere Notennummer aus der Liste oben\n"
            "   wiederholen (nur die, wo \"In dieser Datei?\" = ja steht, sind\n"
            "   ueberhaupt noetig).\n"
        )
        f.write(
            "\nKONKRET FUER TOONTRACK EZDRUMMER 3 (28. August):\n"
            "Kick/Snare/Hihat geschlossen+offen/Crash sind bereits GM-kompatibel\n"
            "auf den Standard-Noten 36/38/42+46/49 -- bei EZdrummer 3 muessten\n"
            "diese normalerweise OHNE Handarbeit an der richtigen Stelle landen.\n"
            "Falls doch nicht (oder fuer Toms/Ride 51/59): Settings -> Mapping in\n"
            "EZdrummer 3 oeffnen, dort den \"Learn\"-Knopf nutzen -- Note in der\n"
            "Piano Roll anspielen/auswaehlen, dann in EZdrummer 3 das gewuenschte\n"
            "Kit-Teil anklicken, direkt zugeordnet. Genauer als die obige manuelle\n"
            "Ziehen-Methode und macht dieselbe Zuordnung dauerhaft fuer das\n"
            "aktuelle Preset.\n"
        )
    print(f"  Noten-Legende geschrieben nach {txt_path}")


def _detect_onsets(y, sr):
    import librosa
    import numpy as np

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    peak_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, backtrack=False)
    strengths = onset_env[peak_frames] if len(peak_frames) else np.array([])
    onset_frames = librosa.onset.onset_backtrack(peak_frames, onset_env) if len(peak_frames) else peak_frames
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)
    return onset_times, strengths


def _strengths_to_velocity(strengths, min_vel=50, max_vel=120):
    import numpy as np

    if len(strengths) == 0:
        return np.array([])
    lo, hi = np.percentile(strengths, 10), np.percentile(strengths, 95)
    if hi <= lo:
        return np.full(len(strengths), (min_vel + max_vel) // 2)
    norm = np.clip((strengths - lo) / (hi - lo), 0, 1)
    return (min_vel + norm * (max_vel - min_vel)).astype(int)


def _remeasure_adtof_velocities(input_audio, notes, window_sec=0.04):
    """Ersetzt die von ADTOF selbst vergebene Velocity durch eine echte,
    aus dem Original-Audio gemessene Schlagstaerke (siehe Docstring oben,
    Abschnitt "ECHTE VELOCITY AUS DEM ORIGINAL-AUDIO"). ADTOFs Fokus liegt
    auf der reinen Erkennung, nicht auf ausdrucksstarker Velocity -- fuer
    eine in Logic gut editierbare und realistisch klingende Datei braucht
    es aber echte Dynamik pro Treffer.

    Vorgehen: direkt am rohen Audiosignal wird in einem kurzen Fenster
    (Standard 40ms) NACH jedem von ADTOF gemeldeten Notenstart die
    RMS-Lautstaerke gemessen -- das misst unmittelbar, wie laut/hart der
    jeweilige Treffer tatsaechlich war (eigener Test bestaetigt: RMS direkt
    am Treffer folgt der echten Anschlagstaerke sehr genau, waehrend die
    reine Onset-Staerke -- also die spektrale Veraenderung, wie sie fuer
    das reine ERKENNEN von Treffern in _detect_onsets/get_drums_midi_step.py
    genutzt wird -- bewusst eher lautstaerke-unabhaengig ist und sich dafuer
    NICHT zuverlaessig eignet). Die gemessenen Werte werden getrennt pro
    Notennummer normalisiert (Kick fuer sich, Snare fuer sich, Hihat fuer
    sich usw.), weil z.B. ein kraeftiger Hihat-Schlag akustisch ganz anders
    "stark" ist als ein kraeftiger Kick-Schlag -- so bekommt jedes
    Instrument seine eigene, aus dem echten Sound abgeleitete leise-bis-
    hart-Bandbreite, statt einer von ADTOF intern vergebenen, kaum
    aussagekraeftigen Velocity."""
    import librosa
    import numpy as np

    if not notes:
        return

    y, sr = librosa.load(input_audio, sr=22050, mono=True)
    n_samples = len(y)
    if n_samples == 0:
        return
    win_len = max(1, int(round(window_sec * sr)))

    by_pitch = {}
    for n in notes:
        by_pitch.setdefault(n.pitch, []).append(n)

    for pitch, pitch_notes in by_pitch.items():
        strengths = []
        for note in pitch_notes:
            start = int(round(note.start * sr))
            start = max(0, min(start, n_samples - 1))
            end = min(n_samples, start + win_len)
            seg = y[start:end]
            strengths.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
        velocities = _strengths_to_velocity(np.array(strengths))
        for note, vel in zip(pitch_notes, velocities):
            note.velocity = int(vel)


def detect_tempo(input_audio, default_bpm=120.0):
    """Erkennt das echte Song-Tempo per Beat-Tracking direkt am kompletten
    Schlagzeug-Stem -- die staerkste verfuegbare Rhythmus-Quelle in diesem
    Skript -- statt der festen 120-BPM-Standardannahme (gleiche Idee wie in
    get_midi_step.py/get_drums_midi_step.py, hier dupliziert damit dieses
    Skript unabhaengig bleibt)."""
    import librosa
    import numpy as np

    # Ehrliche Grenze: Beat-Tracking kann sich gelegentlich um den Faktor 2
    # vertun (halbes oder doppeltes Tempo statt des echten) -- eine bekannte,
    # branchenweite Schwaeche automatischer Tempo-Erkennung, kein Bug dieses
    # Skripts. Falls das Tempo in Logic "komisch krumm" wirkt, einfach x2
    # oder x0.5 probieren.
    try:
        y, sr = librosa.load(input_audio, sr=22050, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        if 40.0 <= bpm <= 220.0:
            return bpm
        print(f"  Erkanntes Tempo ({bpm:.0f} BPM) wirkt unplausibel, nutze Standard {default_bpm:.0f} BPM")
    except Exception as e:
        print(f"  Tempo-Erkennung fehlgeschlagen, nutze Standard {default_bpm:.0f} BPM: {e}")
    return default_bpm


HIHAT_OPEN_DECAY_THRESHOLD = 0.15   # Sekunden -- laenger ausklingend => eher offenes Hihat
BECKEN_RIDE_DECAY_THRESHOLD = 0.45  # Sekunden -- kuerzer/kontrollierter ausklingend => eher Ride statt Crash

# Fusspedal-Chick-Erkennung (siehe Docstring oben, Abschnitt "HIHAT
# FUSSPEDAL/CHICK-ERKENNUNG"): Grenzfrequenz, oberhalb derer Klangenergie
# als "hell/metallisch" (typisch fuer einen Stockschlag) zaehlt, und der
# Mindestanteil davon, unter dem ein Treffer als dumpfer Fusspedal-Chick-
# Verdacht gilt.
HIHAT_PEDAL_BRIGHTNESS_CUTOFF_HZ = 3000.0
HIHAT_PEDAL_BRIGHTNESS_RATIO_THRESHOLD = 0.12
HIHAT_PEDAL_ANALYSIS_WINDOW_SEC = 0.015


def _measure_decay_time(y, sr, onset_time, next_onset_time=None, max_window=1.2, threshold_ratio=0.2):
    """Misst, wie lange (in Sekunden) ein Klang nach dem Einsatz braucht, um
    auf threshold_ratio (Standard 20%) seiner Spitzen-Lautstaerke abzuklingen
    -- grobes Mass fuer 'kurz/trocken' (z.B. geschlossenes Hihat, Ride) vs.
    'lang ausklingend' (offenes Hihat, Crash). Das Messfenster endet
    spaetestens beim naechsten Treffer derselben Kategorie (damit nicht
    versehentlich der naechste Schlag mitgemessen wird) oder nach
    max_window Sekunden."""
    import numpy as np

    start = int(onset_time * sr)
    limit_time = onset_time + max_window
    if next_onset_time is not None:
        limit_time = min(limit_time, next_onset_time)
    end = int(limit_time * sr)
    start = max(0, min(start, len(y) - 1))
    end = max(start + 1, min(end, len(y)))
    seg = y[start:end]
    win = max(1, int(0.01 * sr))  # 10ms-Fenster fuer die Huellkurve
    n_frames = max(1, len(seg) // win)
    if n_frames < 2:
        return 0.0
    env = np.array([
        np.sqrt(np.mean(seg[i * win:(i + 1) * win].astype(np.float64) ** 2))
        for i in range(n_frames)
    ])
    peak = env.max()
    if peak <= 0:
        return 0.0
    peak_idx = int(np.argmax(env))
    threshold = peak * threshold_ratio
    for i in range(peak_idx, len(env)):
        if env[i] < threshold:
            return i * win / sr
    return len(seg) / sr  # nie unter die Schwelle gefallen -> volles Fenster


def _measure_onset_brightness_ratio(y, sr, onset_time, window_sec=HIHAT_PEDAL_ANALYSIS_WINDOW_SEC,
                                     cutoff_hz=HIHAT_PEDAL_BRIGHTNESS_CUTOFF_HZ):
    """Misst den Anteil der Klangenergie oberhalb von cutoff_hz in einem
    kurzen Fenster DIREKT nach dem Einsatz (Onset) -- fuer die Fusspedal-
    Chick-Erkennung (siehe Docstring oben, Abschnitt "HIHAT FUSSPEDAL/
    CHICK-ERKENNUNG"). Ein normaler Stockschlag auf geschlossenes Hihat hat
    einen deutlichen metallischen Transienten mit viel Hochfrequenz-Energie;
    ein Fusspedal-Chick (kein Stock, nur das Zusammenklappen der Becken
    durchs Pedal) klingt spuerbar dumpfer/weicher, mit deutlich weniger
    Hochfrequenz-Anteil. Gibt bei einem zu kurzen/ungueltigen Messfenster
    bewusst 1.0 zurueck (= "hell", keine Umklassifizierung), statt eines
    potenziell falschen Messwerts."""
    import numpy as np

    start = int(onset_time * sr)
    end = min(len(y), start + int(round(window_sec * sr)))
    start = max(0, min(start, len(y) - 1))
    if end <= start + 8:
        return 1.0
    seg = y[start:end].astype(np.float64)
    windowed = seg * np.hanning(len(seg))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(windowed), d=1.0 / sr)
    total_energy = float(np.sum(spectrum ** 2))
    if total_energy <= 0:
        return 1.0
    high_energy = float(np.sum(spectrum[freqs >= cutoff_hz] ** 2))
    return high_energy / total_energy


def _refine_cymbal_articulation(input_audio, notes):
    """Verfeinert ADTOFs grobe Hihat- (nur GM 42) und Becken-Kategorie (nur
    GM 49) NACH der Erkennung: per gemessener Ausklingzeit direkt am
    Original-Audio werden laenger ausklingende Hihat-Treffer zu Open Hi-Hat
    (GM 46) statt geschlossen umklassifiziert, kuerzer/kontrollierter
    ausklingende Becken-Treffer zu Ride Cymbal 2 (GM 59) statt Crash. Unter
    den danach noch als "geschlossen" verbliebenen Hihat-Treffern wird
    zusaetzlich per Klangfarbe (siehe _measure_onset_brightness_ratio, Abschnitt
    "HIHAT FUSSPEDAL/CHICK-ERKENNUNG" im Docstring oben) ein Fusspedal-Chick-
    Verdacht (GM 44, "Hi-Hat Foot Close") herausgefiltert -- ohne Stockschlag
    klingt so ein Treffer deutlich dumpfer, mit viel weniger Hochfrequenz-
    Energie am Einsatz.

    WICHTIG -- ehrlich als Naeherung markiert: sowohl die Ausklingzeit- als
    auch die Klangfarben-Messung sind einfache akustische Masse, kein
    trainierter Klassifikator. ADTOF selbst kennt diese Unterscheidungen gar
    nicht (nur 5 grobe Kategorien, siehe Docstring oben) -- diese
    Nachbearbeitung ist ein bestmoeglicher Zusatzversuch, kein
    zuverlaessiges Ergebnis. Bei Unsicherheit lieber in Logic per Gehoer
    nachpruefen/korrigieren, genau wie bei den anderen bewusst groben
    Stellen dieses Skripts (siehe SETUP-Anleitung/Docstring).

    Eigener Test bestaetigt eine konkrete Fehlerquelle bei der Ausklingzeit-
    Messung: klingt ein Treffer lange nach (z.B. ein offenes Hihat oder ein
    Crash), kann sein Nachklang faelschlich in die Ausklingzeit-Messung des
    DIREKT DANACH folgenden Treffers hineinbluten und diesen falsch
    einordnen -- betrifft praktisch nur Treffer, die sehr kurz (< ca.
    0.3-0.5s) nach einem lange ausklingenden Nachbarn kommen. Die Fusspedal-
    Chick-Erkennung ist NEU und bisher nur mit synthetischen Testsignalen
    verifiziert, noch nicht an echtem Audio -- siehe Docstring."""
    import librosa

    hihat_notes = sorted([n for n in notes if n.pitch == 42], key=lambda n: n.start)
    becken_notes = sorted([n for n in notes if n.pitch == 49], key=lambda n: n.start)
    if not hihat_notes and not becken_notes:
        return 0, 0, 0

    y, sr = librosa.load(input_audio, sr=22050, mono=True)

    def decay_time_for(group, idx):
        note = group[idx]
        next_t = group[idx + 1].start if idx + 1 < len(group) else None
        return _measure_decay_time(y, sr, note.start, next_t)

    n_hihat_open = 0
    still_closed = []
    for i, note in enumerate(hihat_notes):
        if decay_time_for(hihat_notes, i) >= HIHAT_OPEN_DECAY_THRESHOLD:
            note.pitch = 46  # Open Hi-Hat
            n_hihat_open += 1
        else:
            still_closed.append(note)

    # Fusspedal-Chick-Erkennung NUR unter den noch als "geschlossen"
    # verbliebenen Treffern -- offene sind oben schon behandelt.
    n_hihat_pedal = 0
    for note in still_closed:
        brightness = _measure_onset_brightness_ratio(y, sr, note.start)
        if brightness < HIHAT_PEDAL_BRIGHTNESS_RATIO_THRESHOLD:
            note.pitch = 44  # Pedal Hi-Hat / "Hi-Hat Foot Close"
            n_hihat_pedal += 1

    n_becken_ride = 0
    for i, note in enumerate(becken_notes):
        if decay_time_for(becken_notes, i) < BECKEN_RIDE_DECAY_THRESHOLD:
            note.pitch = 59  # Ride Cymbal 2 (bewusst NICHT 51, siehe Docstring oben)
            n_becken_ride += 1

    return n_hihat_open, n_becken_ride, n_hihat_pedal


def _add_extra_instrument_notes(path, instrument, track):
    import librosa
    import pretty_midi

    y, sr = librosa.load(path, sr=22050, mono=True)
    onset_times, strengths = _detect_onsets(y, sr)
    if len(onset_times) == 0:
        print(f"  {instrument}: keine Treffer erkannt")
        return 0
    velocities = _strengths_to_velocity(strengths)
    note_num = EXTRA_GM_NOTE[instrument]
    for t, vel in zip(onset_times, velocities):
        track.notes.append(pretty_midi.Note(velocity=int(vel), pitch=note_num, start=float(t), end=float(t + 0.08)))
    print(f"  {instrument}: {len(onset_times)} Treffer erkannt (per Onset aus eigener Datei)")
    return len(onset_times)


# --- ADTOF-Teil -------------------------------------------------------------


def get_drums_midi_adtof(input_audio: str, output_drums_mid: str, extra_stems: dict, tempo: float = None) -> None:
    # Alle Eingabedateien zuerst pruefen -- bevor das (recht schwere) Modell
    # geladen wird, damit ein simpler Tippfehler im Pfad nicht erst nach
    # mehreren Sekunden Wartezeit auffaellt.
    if not os.path.exists(input_audio):
        raise SystemExit(f"Eingabedatei nicht gefunden: {input_audio}")
    for instrument, path in extra_stems.items():
        if not os.path.exists(path):
            raise SystemExit(f"Eingabedatei fuer --{instrument} nicht gefunden: {path}")

    # Import erst hier drin, damit das Skript wenigstens eine klare
    # Fehlermeldung gibt, falls die Umgebung/Installation fehlt, statt
    # einer kryptischen Traceback direkt beim Start.
    try:
        from adtof.model.model import Model
    except ImportError as e:
        raise SystemExit(
            "ADTOF ist nicht installiert oder die Umgebung ist falsch aktiviert. "
            "Siehe Einrichtung im Docstring dieses Skripts.\n"
            f"Original-Fehler: {e}"
        )

    import pretty_midi

    print("Lade ADTOF-Modell (CRNN, vortrainiert)...")
    model, hparams = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    if not model.weightLoadedFlag:
        raise SystemExit("Modell-Gewichte konnten nicht geladen werden.")

    with tempfile.TemporaryDirectory() as tmp_out:
        print(f"Erkenne Kick/Snare/Hihat/Toms/Becken in {input_audio} ...")
        model.predictFolder(input_audio, tmp_out, **hparams)

        # predictFolder benennt die Ausgabe nach dem Eingabe-Dateinamen
        # (<originalname>.mid), nicht nach dem gewuenschten Ausgabepfad.
        expected_name = os.path.basename(input_audio) + ".mid"
        produced_path = os.path.join(tmp_out, expected_name)
        if not os.path.exists(produced_path):
            raise SystemExit(
                "Kein Ergebnis erzeugt -- moeglicherweise konnte die Audiodatei "
                "nicht gelesen werden (Format pruefen: WAV oder MP3)."
            )
        adtof_midi = pretty_midi.PrettyMIDI(produced_path)

    # WICHTIG (28. August, Nutzer-Fund): wenn ein festes Tempo von aussen
    # mitgegeben wird (stems_web_server.py macht das jetzt fuer JEDEN Stem
    # desselben Songs), IMMER dieses nehmen statt selbst zu erkennen -- sonst
    # bekommt Schlagzeug ein leicht anderes eigenes Tempo als Bass/andere
    # Instrumente (jeder Stem hat sein eigenes, unabhaengig verrauschtes
    # Rhythmus-Signal) und die MIDI-Dateien laufen in Logic nicht synchron --
    # genau das hat der Nutzer beim echten Test bemerkt.
    if tempo is not None:
        bpm = tempo
        print(f"Verwendetes Tempo: {bpm:.1f} BPM (fest vorgegeben, fuer Konsistenz mit den anderen MIDI-Dateien desselben Songs)")
    else:
        print("Erkenne Song-Tempo per Beat-Tracking am kompletten Schlagzeug-Stem...")
        bpm = detect_tempo(input_audio)
        print(f"  Erkanntes Tempo: {bpm:.1f} BPM")

    # Drums-Spur: ADTOF-Kern (Kick/Snare/Hihat/Toms/Becken=49) + optional
    # Becken per Onset (=51) -- Cymbals gehoeren zum Kit.
    drums_track = pretty_midi.Instrument(program=0, is_drum=True, name="Drums (ADTOF)")
    drums_track.notes.extend(adtof_midi.instruments[0].notes if adtof_midi.instruments else [])

    # Kick-Note vereinheitlichen (28. August, auf Nutzerwunsch): ADTOF liefert
    # Kick intern auf GM 35 (Acoustic Bass Drum), get_drums_midi_step.py und
    # Toontrack EZdrummer 3 (bestaetigt) nutzen dagegen 36 (Bass Drum 1) --
    # hier umgemappt, damit alle drei dieselbe Kick-Note verwenden, siehe
    # Docstring oben ("KICK-NOTE VEREINHEITLICHT").
    n_kick_remapped = 0
    for note in drums_track.notes:
        if note.pitch == 35:
            note.pitch = 36
            n_kick_remapped += 1
    if n_kick_remapped:
        print(f"Kick-Note vereinheitlicht: {n_kick_remapped} Treffer von GM 35 auf GM 36 umgemappt (EZdrummer-3-/GM-Standard)")

    print("Unterscheide Hihat offen/geschlossen/Fusspedal und Becken Crash/Ride per Ausklingzeit+Klangfarbe (Naeherung)...")
    n_hihat_open, n_becken_ride, n_hihat_pedal = _refine_cymbal_articulation(input_audio, drums_track.notes)
    print(f"  Hihat: {n_hihat_open} von {sum(1 for n in drums_track.notes if n.pitch in (42, 44, 46))} Treffern als 'offen' eingestuft, "
          f"{n_hihat_pedal} als 'Fusspedal-Chick' eingestuft (NEU, unsicher -- siehe Docstring)")
    print(f"  Becken: {n_becken_ride} von {sum(1 for n in drums_track.notes if n.pitch in (49, 59))} Treffern als 'Ride' eingestuft")

    print("Messe echte Schlagstaerke (Velocity) am Original-Audio nach (statt ADTOFs eigener Platzhalter-Velocity)...")
    _remeasure_adtof_velocities(input_audio, drums_track.notes)

    if extra_stems:
        print("Ergaenze zusaetzliche Drums-Instrumente (Becken) per Onset-Erkennung:")
        for instrument, path in extra_stems.items():
            _add_extra_instrument_notes(path, instrument, drums_track)

    drums_track.notes.sort(key=lambda n: n.start)

    drums_midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drums_midi.instruments.append(drums_track)
    os.makedirs(os.path.dirname(os.path.abspath(output_drums_mid)) or ".", exist_ok=True)
    drums_midi.write(output_drums_mid)
    _write_note_legend(output_drums_mid, DRUMS_NOTE_LEGEND, drums_track, bpm=bpm)

    # Kurze, ehrliche Zusammenfassung ausgeben.
    GM_NAMES = {
        36: "Kick", 38: "Snare", 42: "Hihat (geschlossen)", 44: "Hihat (Fusspedal/Chick, nachklassifiziert)", 46: "Hihat (offen, nachklassifiziert)",
        47: "Toms", 49: "Becken/Crash (ADTOF)", 51: "Becken (Onset, eigene Datei)",
        59: "Becken/Ride (nachklassifiziert)",
    }

    counts = Counter(n.pitch for n in drums_track.notes)
    print(f"\nDRUMS: {len(drums_track.notes)} Noten geschrieben nach {output_drums_mid}")
    for pitch, name in GM_NAMES.items():
        if counts.get(pitch):
            print(f"  {name} (GM {pitch}): {counts[pitch]} Treffer")
    unerkannt = set(counts) - set(GM_NAMES)
    if unerkannt:
        print(f"  Unerwartete Notennummern (bitte melden): {sorted(unerkannt)}")
    print(
        "\nHinweis: die Trefferzahlen sagen nichts darueber aus, ob die Zeitpunkte "
        "wirklich stimmen -- das bitte in Logic gegen das Original-Audio pruefen."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Erkennt Kick/Snare/Hihat/Toms/Becken direkt im kompletten Schlagzeug-Stem "
        "(ADTOF-Modell) und ergaenzt optional ein Ride-Becken per Onset aus einer bereits "
        "einzeln getrennten Datei -- Ausgabe als EINE MIDI-Datei (Drums-Kit)."
    )
    parser.add_argument("input_audio", help="Der EINE komplette Schlagzeug-Stem (WAV oder MP3)")
    parser.add_argument("output_drums_mid", help="Ausgabedatei fuer das Schlagzeug-Kit (.mid)")
    for name in sorted(EXTRA_GM_NOTE):
        parser.add_argument(f"--{name}", metavar="WAV", help=f"Pfad zum bereits getrennten '{name}'-Stem (optional)")
    parser.add_argument(
        "--tempo", type=float, default=None,
        help="Festes Song-Tempo (BPM) verwenden statt es selbst zu erkennen -- "
             "fuer Konsistenz mit anderen MIDI-Dateien desselben Songs (wird von "
             "stems_web_server.py automatisch gesetzt)",
    )
    args = parser.parse_args()

    extra_stems = {name: getattr(args, name) for name in EXTRA_GM_NOTE if getattr(args, name)}
    get_drums_midi_adtof(args.input_audio, args.output_drums_mid, extra_stems, tempo=args.tempo)
