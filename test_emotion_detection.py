"""Unit tests for emotion detection."""

import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Validate dominant emotion mapping from sample sentences."""

    @staticmethod
    def _mock_response(anger, disgust, fear, joy, sadness):
        """Build a mocked requests response for the detector."""
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "emotionPredictions": [
                {
                    "emotion": {
                        "anger": anger,
                        "disgust": disgust,
                        "fear": fear,
                        "joy": joy,
                        "sadness": sadness,
                    }
                }
            ]
        }
        return response

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_joy(self, mock_post) -> None:
        """Joy sentence should produce joy as dominant emotion."""
        mock_post.return_value = self._mock_response(0.02, 0.01, 0.04, 0.88, 0.05)
        result = emotion_detector("I am glad this happened")
        self.assertEqual(result["dominant_emotion"], "joy")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_anger(self, mock_post) -> None:
        """Anger sentence should produce anger as dominant emotion."""
        mock_post.return_value = self._mock_response(0.78, 0.02, 0.05, 0.10, 0.05)
        result = emotion_detector("I am really mad about this")
        self.assertEqual(result["dominant_emotion"], "anger")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_disgust(self, mock_post) -> None:
        """Disgust sentence should produce disgust as dominant emotion."""
        mock_post.return_value = self._mock_response(0.06, 0.80, 0.03, 0.04, 0.07)
        result = emotion_detector("I feel disgusted just hearing about this")
        self.assertEqual(result["dominant_emotion"], "disgust")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_sadness(self, mock_post) -> None:
        """Sad sentence should produce sadness as dominant emotion."""
        mock_post.return_value = self._mock_response(0.02, 0.03, 0.04, 0.06, 0.85)
        result = emotion_detector("I am so sad about this")
        self.assertEqual(result["dominant_emotion"], "sadness")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_detects_fear(self, mock_post) -> None:
        """Fear sentence should produce fear as dominant emotion."""
        mock_post.return_value = self._mock_response(0.02, 0.04, 0.81, 0.07, 0.06)
        result = emotion_detector("I am really afraid this will happen")
        self.assertEqual(result["dominant_emotion"], "fear")


if __name__ == "__main__":
    unittest.main()

