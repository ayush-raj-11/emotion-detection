# EDGE_PLAN.md — Edge / Offline Deployment Plan

## ArvyaX Emotional Intelligence System

---

## Overview

This document describes how the ArvyaX emotional state prediction system can be deployed on mobile devices and run fully on-device (offline), covering model size, latency, tradeoffs, and robustness handling.

---

## Current Model Architecture (Server / Cloud)

| Component | Type | Approximate Size |
|---|---|---|
| TF-IDF Vectorizer (state) | sklearn sparse | ~2 MB |
| TF-IDF Vectorizer (intensity) | sklearn sparse | ~1 MB |
| XGBoost Classifier (state) | XGBoost | ~8 MB |
| Intensity Lookup Table | Pandas DataFrame | < 0.1 MB |
| VADER Sentiment Analyzer | Rule-based dictionary | ~2 MB |
| Feature engineering logic | Python code | < 0.5 MB |
| **Total** | | **~14 MB** |

This is already within mobile deployment range.

---

## Deployment Approach: Mobile / On-Device

### Target Platforms
- **iOS:** Core ML (ONNX → CoreML conversion)
- **Android:** TensorFlow Lite or ONNX Runtime Mobile
- **Cross-platform Flutter/React Native apps:** ONNX Runtime (universal)

### Strategy: Lightweight Hybrid Pipeline

```
[User Input]
     ↓
[Text Feature Extraction — On Device]
  - Word count, char count
  - VADER (ported or pre-computed)
  - Keyword keyword matching (positive/negative/uncertain word lists)
     ↓
[Metadata Feature Assembly — On Device]
  - stress, energy, time_of_day, face_hint, prev_mood, reflection_quality
     ↓
[XGBoost Inference — On Device via ONNX]
  - Predicted emotional state + confidence scores
     ↓
[Intensity Lookup — On Device]
  - JSON/SQLite lookup table (~150 rows)
     ↓
[Decision Engine — On Device Rule Logic]
  - what_to_do, when_to_do (pure if/else, no model needed)
     ↓
[Output]
```

Everything runs **offline**. No network call required.

---

## Model Size Optimization

### Step 1: Export XGBoost to ONNX

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnx

# Convert XGBoost model to ONNX
onnx_model = convert_sklearn(
    model_state,
    initial_types=[("input", FloatTensorType([None, X_train.shape[1]]))],
    target_opset=15
)
with open("models/state_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
```

Typical ONNX XGBoost size: **3–6 MB** (down from 8 MB pickle).

### Step 2: Quantize ONNX Model

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "models/state_model.onnx",
    "models/state_model_quantized.onnx",
    weight_type=QuantType.QUInt8
)
```

After INT8 quantization: **~1.5–2.5 MB**, with < 2% accuracy drop in practice.

### Step 3: Replace TF-IDF with Pre-computed Hash Features

Instead of a full TF-IDF vocabulary (500 terms × float32 = ~2 MB), use a **feature hashing trick**:

```python
from sklearn.feature_extraction.text import HashingVectorizer

hashing_vec = HashingVectorizer(
    n_features=2**14,  # 16384 buckets
    ngram_range=(1, 2),
    norm="l2",
    alternate_sign=False
)
```

HashingVectorizer requires **zero storage** — it computes on-the-fly deterministically. No vocabulary file needed on device.

### Step 4: Port VADER to Lightweight Version

VADER's full lexicon is ~2 MB. Options:
- **Keep VADER as-is:** Still < 2 MB, acceptable for mobile
- **Distill to smaller lexicon:** Keep only the top 1000 most common emotional words (~0.1 MB)
- **Use a rule-based substitute:** Simple positive/negative word lists from training data analysis (~0.05 MB)

### Resulting On-Device Bundle Size

| Component | Optimized Size |
|---|---|
| ONNX quantized model | ~2 MB |
| Hashing vectorizer (no vocab) | 0 MB |
| Keyword lists (JSON) | ~0.05 MB |
| Intensity lookup (JSON/SQLite) | ~0.02 MB |
| Decision engine (code) | ~0.01 MB |
| Lightweight sentiment lexicon | ~0.1 MB |
| **Total** | **~2.2 MB** |

Well within iOS App Store (< 100 MB OTA) and Android APK budget constraints.

---

## Latency Estimates

| Operation | Estimated Time | Device |
|---|---|---|
| Text preprocessing + tokenization | ~5 ms | Mid-range Android |
| Feature hashing (2^14 features) | ~8 ms | Mid-range Android |
| Metadata feature assembly | ~1 ms | Any |
| ONNX Runtime inference (XGBoost) | ~15–30 ms | Mid-range Android |
| Intensity lookup (SQLite) | ~1 ms | Any |
| Decision engine (if/else) | < 1 ms | Any |
| **Total end-to-end** | **~30–45 ms** | Mid-range Android |
| **Total end-to-end** | **~10–20 ms** | iPhone 12+ |

This is well under the 100 ms threshold for perceived "instant" response.

---

## Tradeoffs

### Accuracy vs Size
| Model Variant | F1 (Weighted) | Size | Latency |
|---|---|---|---|
| Full XGBoost + TF-IDF | ~0.60 | 14 MB | 5 ms (server) |
| ONNX quantized | ~0.59 | 2.2 MB | 30–45 ms (mobile) |
| Hashing + ONNX | ~0.57 | 2.1 MB | 25–40 ms (mobile) |
| Rule-based only | ~0.42 | < 0.1 MB | < 5 ms (mobile) |

The ONNX quantized version provides the best accuracy-to-size ratio.

### Privacy
Running fully on-device means **no user journal text ever leaves the device**. This is a significant privacy advantage and aligns with mental health app regulations (GDPR, HIPAA-adjacent best practices).

### Offline Capability
Full offline operation means:
- Works in airplane mode, rural areas, low-connectivity environments
- No dependency on server uptime
- No API cost per inference

### Update Strategy
- Model weights updated via background silent app updates (OTA)
- Feature engineering logic updates via JavaScript/config bundles (no app store review)
- Lookup table updated via small JSON file pushed from server

---

## Robustness: Handling Edge Cases On-Device

### Very Short Text (< 5 words)

```python
if word_count < 5:
    uncertain_flag = 1
    # Fall back to metadata-only prediction
    if stress >= 4:
        predicted_state = "restless"
    elif energy <= 2:
        predicted_state = "overwhelmed"
    else:
        predicted_state = "neutral"
    confidence = 0.40  # forced low
```

### Missing Values On-Device

| Feature | Missing Handling |
|---|---|
| `sleep_hours` | Fill with 6.0 (global median) |
| `face_emotion_hint` | Fill with "neutral_face" |
| `previous_day_mood` | Fill with "neutral" |
| `stress_level` | Request re-entry (required field) |
| `energy_level` | Request re-entry (required field) |

### Contradictory Signals

```python
# Example: happy_face + very negative text
if face_emotion == "happy_face" and vader_compound < -0.5:
    uncertain_flag = 1
    confidence = min(confidence, 0.55)

# Example: stress=5 but calm text
if stress_level == 5 and vader_compound > 0.5:
    uncertain_flag = 1
    # Bias toward negative state
    # Reduce probability of calm/focused by 0.15
```

### Language Detection

```python
import langdetect  # 1.5 MB, or use a simpler heuristic

def is_english(text):
    # Simple heuristic: fraction of ASCII characters
    ascii_ratio = sum(c.isascii() for c in text) / max(len(text), 1)
    return ascii_ratio > 0.85

if not is_english(journal_text):
    uncertain_flag = 1
    confidence = 0.35
    # Fall back to metadata-only prediction
```

---

## Deployment Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│                  Mobile App                       │
│                                                   │
│  ┌──────────────┐    ┌─────────────────────────┐ │
│  │  User Input  │    │  On-Device ML Pipeline  │ │
│  │  - Text      │ →  │  - Feature Engineering  │ │
│  │  - Metadata  │    │  - ONNX Inference       │ │
│  └──────────────┘    │  - Lookup Table         │ │
│                       │  - Decision Engine      │ │
│                       └─────────────────────────┘ │
│                                ↓                  │
│                       ┌─────────────────────────┐ │
│                       │  Output                  │ │
│                       │  predicted_state         │ │
│                       │  predicted_intensity     │ │
│                       │  what_to_do / when_to_do │ │
│                       │  confidence / uncertainty│ │
│                       └─────────────────────────┘ │
└─────────────────────────────────────────────────┘
                ↕ (Background sync only)
         ┌──────────────────┐
         │  Server          │
         │  - Model updates │
         │  - Lookup table  │
         │  - Config        │
         └──────────────────┘
```

No user text is ever sent to the server. Only anonymized aggregate usage metrics (optional, opt-in).

---

## Recommended Tech Stack for Mobile

| Layer | iOS | Android | Cross-platform |
|---|---|---|---|
| Inference engine | Core ML + ONNX Runtime | ONNX Runtime Android | ONNX Runtime |
| Feature hashing | Swift/Objective-C port | Kotlin/Java port | Dart (Flutter) |
| Local storage | Core Data / SQLite | Room / SQLite | SQLite (via plugin) |
| Background sync | Background App Refresh | WorkManager | Platform-specific |

---

## Future Enhancements

1. **On-device fine-tuning:** Use federated learning to personalize the model to each user's writing style without sharing data
2. **TinyBERT / DistilBERT:** Replace XGBoost + TF-IDF with a 14 MB quantized transformer for ~10% F1 gain
3. **Ambience audio analysis:** Use the device microphone during sessions to detect ambient sound type on-device
4. **Wearable integration:** Ingest heart rate / HRV from Apple Watch or Wear OS to improve stress/energy signals
