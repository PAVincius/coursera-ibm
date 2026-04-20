"""Core emotion detection logic using IBM Watson NLP."""

from __future__ import annotations

from typing import Dict, Optional

import requests

WATSON_NLP_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
WATSON_MODEL_ID = "emotion_aggregated-workflow_lang_en_stock"
REQUEST_TIMEOUT_SECONDS = 10


def _empty_emotion_result() -> Dict[str, Optional[float]]:
    """Return the assignment-required empty response structure."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def emotion_detector(text_to_analyse: str) -> Dict[str, Optional[float]]:
    """Detect emotions from text and return formatted score output.

    Returns all values as ``None`` when the input is invalid or the
    remote service responds with status code 400.
    """
    if not text_to_analyse or not text_to_analyse.strip():
        return _empty_emotion_result()

    headers = {
        "grpc-metadata-mm-model-id": WATSON_MODEL_ID,
    }
    payload = {"raw_document": {"text": text_to_analyse}}

    try:
        response = requests.post(
            WATSON_NLP_URL,
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return _empty_emotion_result()

    if response.status_code == 400:
        return _empty_emotion_result()

    try:
        emotion_data = response.json()["emotionPredictions"][0]["emotion"]
        anger = emotion_data["anger"]
        disgust = emotion_data["disgust"]
        fear = emotion_data["fear"]
        joy = emotion_data["joy"]
        sadness = emotion_data["sadness"]
    except (ValueError, KeyError, IndexError, TypeError):
        return _empty_emotion_result()

    dominant_emotion = max(
        {
            "anger": anger,
            "disgust": disgust,
            "fear": fear,
            "joy": joy,
            "sadness": sadness,
        },
        key=lambda emotion: emotion_data[emotion],
    )

    return {
        "anger": anger,
        "disgust": disgust,
        "fear": fear,
        "joy": joy,
        "sadness": sadness,
        "dominant_emotion": dominant_emotion,
    }

