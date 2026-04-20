# Emotion Detector Final Project

This project builds an emotion detector using IBM Watson NLP and exposes it through a Flask web interface.

## Project Structure

- `EmotionDetection/emotion_detection.py`: core API call and response formatting.
- `EmotionDetection/__init__.py`: package export for `emotion_detector`.
- `test_emotion_detection.py`: unit tests for dominant emotion behavior.
- `server.py`: Flask app routes for browser/API usage.

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install flask requests pylint
```

## Run Tests

```bash
python -m unittest test_emotion_detection.py
```

## Run Web App

```bash
python server.py
```

Then open `http://127.0.0.1:5000/`.

## Output Format

The detector returns:

```python
{
    "anger": float | None,
    "disgust": float | None,
    "fear": float | None,
    "joy": float | None,
    "sadness": float | None,
    "dominant_emotion": str | None
}
```
