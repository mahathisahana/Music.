# AI Music Studio (Sonora)

A responsive browser-based music creation website with a Python LSTM training module.

## Project structure

```text
ai-music-studio/
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── data/
│   │   └── (place MIDI training files here)
│   └── models/
│       └── (trained model is saved here)
└── README.md
```

## Run the website immediately

1. Open `frontend/index.html` in Chrome, or use VS Code Live Server.
2. Choose a genre, tempo, track length and instrument.
3. Press **Generate my music**.
4. Press Play to listen, and Download MIDI to save the generated track.

The browser version uses a procedural note-sequence generator and Web Audio API. It works without a server or API key and is suitable for GitHub Pages.

## Publish the website on GitHub Pages

1. Create a GitHub repository, for example `ai-music-studio`.
2. Upload the contents of the `frontend` folder to the repository root (so `index.html` is at the root).
3. Open **Settings → Pages**.
4. Under Build and deployment, select **Deploy from a branch**.
5. Select `main` and `/ (root)`, then Save.
6. Wait for GitHub Pages to publish the site.

## Run the Python backend locally

Use Python 3.10 or 3.11.

```bash
cd backend
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

macOS/Linux:
```bash
source venv/bin/activate
```

Install dependencies and start the API:

```bash
pip install -r requirements.txt
python app.py
```

The API runs at `http://127.0.0.1:5000`.

## Train the LSTM model

1. Add legally usable `.mid` or `.midi` files into `backend/data/`.
2. Install the requirements.
3. Run:

```bash
python train_model.py
```

The trained model and note vocabulary are saved under `backend/models/`.

**Important project distinction:** GitHub Pages serves static frontend files only. The Python Flask API and TensorFlow model need a Python-capable host (or local Python) to run. The browser generator remains usable without that backend.
