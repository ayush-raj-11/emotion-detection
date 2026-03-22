# ArvyaX ML Internship Assignment — README

## Project Overview

This project builds an end-to-end pipeline that takes user inputs (journal reflections + contextual signals) and produces:

1. **Emotional State Prediction** (`predicted_state`)
2. **Intensity Prediction** (`predicted_intensity`)
3. **Decision Layer** (`what_to_do`, `when_to_do`)
4. **Uncertainty Scores** (`confidence`, `uncertain_flag`)

---

## Setup Instructions

### Requirements

```
Python >= 3.9
pandas
numpy
scikit-learn
xgboost
vaderSentiment
scipy
matplotlib
seaborn
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost vaderSentiment scipy matplotlib seaborn
```

### Run the Pipeline

```bash
jupyter notebook Final.ipynb
```

Or run all cells top to bottom. Ensure `training.csv` and `test.csv` are in the working directory.

---

## Approach

### Data Cleaning

- **`face_emotion_hint`**: `"none"` treated as NaN; imputed per emotional_state group mode (train), global mode (test).
- **`sleep_hours`**: Imputed using per-emotional_state median (train), global median (test).
- **`previous_day_mood`**: ~15 rows with missing values dropped from train; imputed with mode in test.
- **`time_of_day`**: `"early_morning"` collapsed into `"morning"` (only 25 occurrences).

### Feature Engineering

#### Text Features
- Word count, character length, question-mark presence
- VADER sentiment scores (compound, pos, neg, neu)
- Custom keyword counts: `pos_word_count`, `neg_word_count`, `uncertain_word_count`
- Emotion word ratio, contrast word count/flag

#### Reflection Quality & Ambience (One-hot)
- `rq_clear`, `rq_vague`, `rq_conflicted`
- `amb_forest`, `amb_ocean`, `amb_rain`, `amb_cafe`, `amb_mountain`

#### Session Features
- `is_short_session` (< 10 min), `duration_log`

#### Sleep Features
- `sleep_deficit` (max(0, 7 - sleep_hours)), `is_sleep_deprived`

#### Energy + Stress Features
- `stress_energy_ratio`, `stress_energy_product`
- `is_low_energy`, `is_high_stress`, `high_energy_high_stress`

#### Time Features (One-hot)
- `tod_morning`, `tod_afternoon`, `tod_evening`, `tod_night`

#### Previous Mood Features
- Ordinal encoding + one-hot
- `is_prev_positive`, `is_prev_negative`, `mood_continuity`

#### Face Emotion Features
- Ordinal encoding + one-hot, `is_tired_face`, `is_happy_face`

#### Interaction Features
- `stress_sleep_conflict`, `night_low_energy`, `morning_high_stress`
- `face_text_conflict` (happy face + negative text)
- `stress_vague_conflict`

#### Intensity-Specific Features
- `sentiment_magnitude`, `sentiment_extremity`
- `exhaustion_signal = stress × (6 − energy)`
- `activation_signal = energy × stress`
- `total_deviation` = |stress−3| + |energy−3|
- High/low intensity word counts, exclamation count, CAPS word count
- `rq_intensity_signal` (1=clear → 3=conflicted)

---

## Model Choice

### Part 1 — Emotional State Prediction

**Model:** XGBoost Classifier  
**Features:** TF-IDF (500 unigrams+bigrams, sublinear_tf) + 60 engineered meta-features  
**Validation:** 5-fold StratifiedKFold  
**Mean CV F1 (weighted):** ~0.60  

XGBoost was chosen because:
- Handles mixed sparse (TF-IDF) + dense (metadata) inputs efficiently
- Built-in regularization prevents overfitting on the noisy dataset
- Fast and interpretable feature importances

### Part 2 — Intensity Prediction

**Approach:** Regression vs Classification — treated as a **classification problem** (ordinal 1–5) because:
- The distribution is nearly uniform across intensity bins (≈226–277 per class)
- Semantic gaps between adjacent integers are roughly equal
- Ordinal structure but no strong linear signal (ANOVA p=0.335)

**Method:** Hybrid Lookup Table  
- Level 1: Exact match on (emotional_state, stress_level, energy_level) if ≥3 samples
- Level 2: Match on (emotional_state, stress_level)
- Level 3: Match on (emotional_state)
- Level 4: Global mean

**Validation RMSE:** 1.298 vs baseline (mean) 1.381  
**Within-1 accuracy:** 73.8%

> **Why lookup over ML?** Correlation analysis showed very weak linear signals (all r < 0.06). ANOVA of intensity across emotional states yielded p=0.335 (non-significant). The lookup method beats the statistical baseline reliably and is fully interpretable.

---

## Decision Engine

### What to Do

| Emotional State | Condition | Activity |
|---|---|---|
| overwhelmed | intensity ≥ 4 | rest |
| overwhelmed | intensity < 4 | grounding |
| restless | stress ≥ 4 | box_breathing |
| restless | stress < 4 | journaling |
| focused | energy ≥ 3 | deep_work |
| focused | energy < 3 | light_planning |
| calm | energy ≥ 3 | light_planning |
| calm | energy < 3 | rest |
| mixed | — | journaling |
| neutral | — | movement |

### When to Do It

| Condition | Timing |
|---|---|
| intensity ≥ 4 OR stress ≥ 4 | now |
| night + intensity ≤ 2 | tomorrow_morning |
| morning + intensity ≤ 2 | within_15_min |
| morning + intensity > 2 | now |
| afternoon + intensity ≤ 2 | later_today |
| afternoon + intensity > 2 | within_15_min |
| evening | tonight |
| night | tomorrow_morning |

---

## How to Run

### Option 1: Training & Batch Prediction (Jupyter)

1. Place `training.csv` and `test.csv` in the project directory.
2. Open and run `Final.ipynb` end-to-end.
3. Output: `predictions.csv` with columns:
   - `id`, `predicted_state`, `predicted_intensity`, `confidence`, `uncertain_flag`, `what_to_do`, `when_to_do`
4. Saved model artifacts: `models/artifacts.pkl`

### Option 2: Web Application (Flask API)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Start the Flask server:
   ```bash
   python app.py
   ```

3. Open browser to `http://localhost:5000`

4. Enter inputs via the web interface (journal text, ambience type, duration, sleep hours, energy level, stress level, time of day, previous mood, face emotion, reflection quality)

5. View predictions: emotional state, intensity, confidence score, recommended activity, and timing

### Project Structure

```
├── app.py                      # Flask web application
├── inference.py                # ML inference module
├── Final.ipynb                 # Training & analysis notebook
├── requirements.txt            # Python dependencies
├── models/
│   └── artifacts.pkl          # Trained model artifacts
├── templates/
│   └── index.html             # Web interface
├── training.csv               # Training data
├── test.csv                   # Test data (batch prediction)
└── predictions.csv            # Output predictions
```

---

## Output Files

| File | Description |
|---|---|
| `predictions.csv` | Final predictions for 110 test samples |
| `models/artifacts.pkl` | All trained models and vectorizers |
| `confusion_matrix.png` | Emotional state validation confusion matrix |
| `intensity_per_state.png` | Intensity distribution per emotional state |
| `intensity_comparison.png` | RMSE comparison: baseline vs hybrid |
