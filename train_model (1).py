"""
Train a simple next-note LSTM model from MIDI files in backend/data/.
Run: python train_model.py
"""
from pathlib import Path
import json
import numpy as np
import pretty_midi
import tensorflow as tf
from tensorflow.keras import layers, models

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)
SEQUENCE_LENGTH = 32

def read_midi_notes(path):
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        notes.extend(instrument.notes)
    notes.sort(key=lambda n: n.start)
    return [int(n.pitch) for n in notes]

def main():
    midi_files = list(DATA_DIR.glob("*.mid")) + list(DATA_DIR.glob("*.midi"))
    if not midi_files:
        raise SystemExit("No MIDI files found. Put .mid/.midi files in backend/data/ and run again.")
    sequences = []
    for file in midi_files:
        pitches = read_midi_notes(file)
        if len(pitches) > SEQUENCE_LENGTH:
            sequences.append(pitches)
    if not sequences:
        raise SystemExit("MIDI files did not contain enough pitched notes to train.")

    vocabulary = sorted({pitch for seq in sequences for pitch in seq})
    to_id = {pitch: i for i, pitch in enumerate(vocabulary)}
    X, y = [], []
    for seq in sequences:
        encoded = [to_id[p] for p in seq]
        for i in range(len(encoded) - SEQUENCE_LENGTH):
            X.append(encoded[i:i + SEQUENCE_LENGTH])
            y.append(encoded[i + SEQUENCE_LENGTH])
    X = np.asarray(X, dtype=np.int32)
    y = tf.keras.utils.to_categorical(y, num_classes=len(vocabulary))

    model = models.Sequential([
        layers.Input(shape=(SEQUENCE_LENGTH,)),
        layers.Embedding(len(vocabulary), 96),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(128),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(vocabulary), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(X, y, epochs=35, batch_size=64, validation_split=0.1, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    ])
    model.save(MODEL_DIR / "music_lstm.keras")
    (MODEL_DIR / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    print(f"Training complete. Saved model with {len(vocabulary)} pitches.")

if __name__ == "__main__":
    main()
