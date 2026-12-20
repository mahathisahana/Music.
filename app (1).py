"""Optional Flask API for LSTM-based MIDI generation."""
from pathlib import Path
import json
import random
import numpy as np
import pretty_midi
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "music_lstm.keras"
VOCAB_PATH = BASE / "models" / "vocabulary.json"
app = Flask(__name__)
CORS(app)
model = None
vocabulary = None

def load_model_if_available():
    global model, vocabulary
    if MODEL_PATH.exists() and VOCAB_PATH.exists():
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODEL_PATH)
            vocabulary = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print("Could not load LSTM model:", exc)

def generate_pitches(count=48):
    if model is not None and vocabulary:
        seq_len = model.input_shape[1]
        seed = [random.randrange(len(vocabulary)) for _ in range(seq_len)]
        result = []
        for _ in range(count):
            probs = model.predict(np.array([seed]), verbose=0)[0]
            idx = int(np.random.choice(len(probs), p=probs / probs.sum()))
            result.append(int(vocabulary[idx]))
            seed = seed[1:] + [idx]
        return result
    # Fallback keeps the API usable before a model has been trained.
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    result = [random.choice(scale)]
    for _ in range(count - 1):
        near = [p for p in scale if abs(p - result[-1]) <= 5] or scale
        result.append(random.choice(near))
    return result

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "lstm_model_loaded": model is not None})

@app.post("/api/generate")
def generate():
    data = request.get_json(silent=True) or {}
    bpm = max(60, min(180, int(data.get("tempo", 110))))
    seconds = max(10, min(60, int(data.get("duration", 30))))
    count = max(12, int(seconds * bpm / 60))
    pitches = generate_pitches(count)
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    instrument = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Acoustic Grand Piano"))
    beat = 60.0 / bpm
    for i, pitch in enumerate(pitches):
        start = i * beat
        instrument.notes.append(pretty_midi.Note(
            velocity=90, pitch=int(pitch), start=start, end=start + beat * 0.7
        ))
    midi.instruments.append(instrument)
    output = BASE / "generated_music.mid"
    midi.write(str(output))
    return send_file(output, as_attachment=True, download_name="sonora-generated.mid", mimetype="audio/midi")

if __name__ == "__main__":
    load_model_if_available()
    print("Sonora API ready at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
