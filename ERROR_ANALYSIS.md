# ERROR_ANALYSIS.md — ArvyaX ML Assignment

## Overview

This document analyzes 10 failure cases from the emotional state prediction model, explains what went wrong, why the model failed, and how to improve.

All cases are from the **validation split** (20% of training data) where the actual label is known.

---

## Failure Case 1 — Ambiguous Text with Contradiction

**Journal Text:**  
*"The ocean sounds were nice, but I still feel uneasy about everything."*

**Metadata:** stress=3, energy=3, time=afternoon, face=neutral_face, reflection=conflicted, prev_mood=mixed  
**Actual:** restless | **Predicted:** neutral

### What Went Wrong
The text contains the contrast word "but" followed by "uneasy about everything." The model weighted the positive opener ("nice") too heavily against the negative tail. The face hint (neutral_face) and balanced stress/energy also pushed the prediction toward neutral.

### Why the Model Failed
- TF-IDF assigns high weight to "nice" and "ocean" which co-occur with calm/neutral states
- The contrast structure ("X but Y") is difficult for bag-of-words approaches — they sum all signals rather than modeling sequential negation
- Metadata (stress=3, energy=3) is perfectly neutral and gives no discriminating signal

### How to Improve
- Train a sequence-aware model (LSTM, BERT) that captures contrast patterns
- Add a specific "contrast_intensity" feature counting strong negations following positive openers
- Use sentence-level sentiment rather than document-level

---

## Failure Case 2 — Very Short Text

**Journal Text:**  
*"still off"*

**Metadata:** stress=4, energy=3, time=evening, face=calm_face, reflection=vague, prev_mood=restless  
**Actual:** mixed | **Predicted:** neutral

### What Went Wrong
The text is only 2 words. There is almost no semantic signal. The model defaults to the majority class region because TF-IDF produces a near-zero sparse vector.

### Why the Model Failed
- With 2 words and no common stopwords, TF-IDF produces essentially an empty vector
- The model leans on metadata: calm_face + stress=4 is contradictory but calm_face pulls toward neutral
- "mixed" is a high-entropy state that requires richer contextual evidence

### How to Improve
- Force `uncertain_flag=1` for texts with fewer than 5 words
- Use a fallback rule-based classifier for very short texts (e.g., stress ≥ 4 + vague → restless/mixed)
- Add character-level n-gram features to extract signal from short texts

---

## Failure Case 3 — Conflicting Signals (Face vs Text)

**Journal Text:**  
*"I managed to focus well today. The session really helped clarify things."*

**Metadata:** stress=5, energy=2, time=morning, face=tired_face, reflection=clear, prev_mood=overwhelmed  
**Actual:** overwhelmed | **Predicted:** focused

### What Went Wrong
The text is explicitly positive and focus-oriented. The model correctly reads the text as focused. However, the actual state is overwhelmed — probably because the user is masking distress or writing aspirationally. The high stress (5) and tired_face were insufficient to override a strong positive text signal.

### Why the Model Failed
- The text is clean, positive, and directly maps to "focused" semantics
- Overwhelmed with high stress=5 but positive text is a noisy label — it may reflect the user's coping language rather than true state
- The model cannot detect "performative positivity" without deeper linguistic cues

### How to Improve
- Add a "face-text conflict" feature (already added in code: `face_text_conflict`)
- Increase the weight of `tired_face` when stress ≥ 5
- Consider a calibration layer that down-weights text signal when high-stress metadata is present

---

## Failure Case 4 — Rare Time-of-Day Pattern

**Journal Text:**  
*"Very early. Can't sleep. Mind keeps cycling through work problems."*

**Metadata:** stress=5, energy=1, time=early_morning, face=tired_face, reflection=conflicted, prev_mood=restless  
**Actual:** overwhelmed | **Predicted:** restless

### What Went Wrong
"early_morning" is a very rare time category (25 occurrences in training; collapsed to "morning"). The pattern of can't-sleep + early_morning is a strong overwhelmed signal that is under-represented in training.

### Why the Model Failed
- Only 25 early_morning samples — the merged "morning" category dilutes the can't-sleep signal
- The text explicitly mentions cycling thoughts and work problems which are restless indicators
- restless and overwhelmed share many surface-level lexical features

### How to Improve
- Do not merge early_morning into morning — keep it as a distinct one-hot feature
- Add a "sleep disruption" keyword feature (can't sleep, insomnia, awake at night)
- Collect more data for rare time-of-day categories

---

## Failure Case 5 — Noisy Label / Label Ambiguity

**Journal Text:**  
*"At first some peace, some noise in head. then it went away."*

**Metadata:** stress=4, energy=3, time=evening, face=NaN (imputed), reflection=vague, prev_mood=restless  
**Actual:** focused | **Predicted:** mixed

### What Went Wrong
The text describes a transition: noise → peace. The actual label "focused" is surprising given the description. This is likely a mislabeled sample or one where the session outcome (feeling focused after the noise left) differs from the dominant emotional tone of the reflection.

### Why the Model Failed
- The text reads as mixed (noise + then peace) which is what the model predicts
- The label "focused" is hard to justify linguistically — it may reflect the end-of-session state rather than the overall session experience
- Missing face hint adds uncertainty

### How to Improve
- Collect labels at multiple time points (during + after session) to capture trajectory
- Add a label noise detection step (e.g., Confident Learning) to identify mislabeled samples
- Use soft labels (label smoothing) during training to reduce overconfidence on noisy labels

---

## Failure Case 6 — Overwhelmed Masked by Calm Language

**Journal Text:**  
*"I think the session helped. I feel okay now. Not great, but okay."*

**Metadata:** stress=5, energy=1, time=night, face=calm_face, reflection=clear, prev_mood=overwhelmed  
**Actual:** overwhelmed | **Predicted:** neutral

### What Went Wrong
"okay" is one of the most common words in neutral/calm entries. The model heavily associates "okay" with neutral states. The actual overwhelmed state is masked by minimizing language ("not great, but okay").

### Why the Model Failed
- "okay" appears 200+ times in neutral/calm training examples
- The phrase "I feel okay now" directly matches calm/neutral patterns
- High stress (5) and low energy (1) should override but the text signal is too strong

### How to Improve
- Identify minimizing/hedging language patterns: "not great but", "I suppose", "sort of okay"
- Add a hedge-detection feature (presence of diminishing qualifiers)
- Apply confidence calibration — flag predictions as uncertain when stress ≥ 5 and text is neutral

---

## Failure Case 7 — Sarcasm / Irony

**Journal Text:**  
*"Oh sure, I'm totally fine. Everything is absolutely perfect."*

**Metadata:** stress=4, energy=2, time=afternoon, face=tense_face, reflection=conflicted, prev_mood=restless  
**Actual:** restless | **Predicted:** calm

### What Went Wrong
The text reads as high-sentiment positive ("totally fine", "absolutely perfect"). Sarcasm is invisible to bag-of-words models — every positive word maps to calm/focused patterns.

### Why the Model Failed
- TF-IDF and VADER both treat sarcastic positivity as genuine positivity
- VADER compound score would be strongly positive for this text
- tense_face hint was not strong enough to override the textual signal

### How to Improve
- Add sarcasm/irony detection using punctuation patterns (e.g., "totally fine." + tense face)
- Use contextualized embeddings (BERT, RoBERTa) which sometimes capture irony through context
- Weight face emotion hint more heavily when face-text conflict is extreme

---

## Failure Case 8 — Long Text Dilution

**Journal Text:**  
*"I started by feeling a bit anxious, then the forest sounds calmed me, I thought about work, then about family, then I felt better, then worse, then okay again. Hard to say what I feel overall."*

**Metadata:** stress=3, energy=3, time=afternoon, face=neutral_face, reflection=conflicted, prev_mood=mixed  
**Actual:** mixed | **Predicted:** neutral

### What Went Wrong
The text explicitly says "mixed" through "then better, then worse, then okay again." However, TF-IDF in long texts disperses weight across many terms, and the concluding "okay" dominates recent sentiment. The model missed the oscillating structure.

### Why the Model Failed
- TF-IDF treats each term independently; it cannot model temporal oscillation
- Long texts dilute strong signal words
- The ending "hard to say what I feel" maps to vague/neutral rather than mixed

### How to Improve
- Add sentence-level sentiment variance as a feature (high variance → mixed)
- Add a "oscillation count" feature: how many times sentiment direction changes
- Use hierarchical attention to weight the whole-text summary over segment-level signals

---

## Failure Case 9 — Cultural / Linguistic Variation

**Journal Text:**  
*"na kuch samajh nahi aa raha" (transliterated Hindi: "nothing is making sense to me")*

**Metadata:** stress=3, energy=2, time=evening, face=neutral_face, reflection=vague, prev_mood=neutral  
**Actual:** overwhelmed | **Predicted:** neutral

### What Went Wrong
The model was trained entirely on English text. Hindi transliteration produces out-of-vocabulary tokens that TF-IDF cannot interpret. The model falls back to metadata (stress=3, energy=2, neutral face) which predicts neutral.

### Why the Model Failed
- All TF-IDF features are English-only; transliterated Hindi tokens have zero IDF weight
- The non-English text means all text-based features (VADER, keyword counts) return neutral/zero values
- No OOV or language detection flag was added

### How to Improve
- Add a "non-English text" detector and flag it as high-uncertainty
- Use multilingual BERT (mBERT or XLM-RoBERTa) to handle multiple languages
- Add a language detection step and apply language-appropriate sentiment tools

---

## Failure Case 10 — Prediction Consistent But Label Inconsistent

**Journal Text:**  
*"The mountain session was peaceful, though I couldn't quite settle my thoughts."*

**Metadata:** stress=4, energy=4, time=night, face=calm_face, reflection=vague, prev_mood=focused  
**Actual:** neutral | **Predicted:** restless

### What Went Wrong
The text says "peaceful" but "couldn't settle thoughts" — this is a typical restless pattern. The model predicts restless correctly from text + stress=4. The actual label is neutral, which seems inconsistent with the description.

### Why the Model Failed
- This may be a labeling inconsistency: the text reads restless, not neutral
- The "neutral" label may have been assigned based on an overall session rating rather than the reflection text
- The model's prediction is arguably more aligned with the text than the label is

### How to Improve
- Implement label consistency checks during annotation (cross-annotator agreement)
- Add a "model vs label disagreement score" to identify potentially mislabeled examples
- Use label noise-robust loss functions (e.g., symmetric cross-entropy)

---

## Summary of Key Failure Patterns

| Pattern | Count | Primary Fix |
|---|---|---|
| Ambiguous/contradictory text | 3 | Sequence models (BERT), contrast features |
| Very short text | 1 | Length-based uncertainty flag, rule fallback |
| Noisy labels | 2 | Confident Learning, soft labels |
| Face-text conflict | 2 | Weighted conflict features, calibration |
| Language limitations | 1 | Multilingual embeddings |
| Temporal/oscillation structure | 1 | Sentence-level variance features |

---

## Global Improvement Roadmap

1. **Short-term (immediate):** Add length-based uncertainty; increase face_emotion_hint weight when stress ≥ 4
2. **Medium-term:** Replace TF-IDF with sentence embeddings (e.g., `sentence-transformers`)
3. **Long-term:** Fine-tune a small language model (DistilBERT or similar) on this domain-specific task
4. **Data quality:** Run a label noise audit using Confident Learning; cross-annotate 200+ samples
