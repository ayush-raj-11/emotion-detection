# inference.py
# Standalone prediction module — Flask imports this

import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

#  Load artifacts once at startup 
with open('models/artifacts.pkl', 'rb') as f:
    artifacts = pickle.load(f)

model_state               = artifacts['model_state']
tfidf_state               = artifacts['tfidf_state']
tfidf_intensity           = artifacts['tfidf_intensity']
le_state                  = artifacts['le_state']
intensity_lookup          = artifacts['intensity_lookup']
intensity_by_state_stress = artifacts['intensity_by_state_stress']
intensity_by_state        = artifacts['intensity_by_state']
global_intensity_mean     = artifacts['global_intensity_mean']
meta_cols                 = artifacts['meta_cols']
intensity_meta_cols       = artifacts['intensity_meta_cols']
positive_words            = artifacts['positive_words']
negative_words            = artifacts['negative_words']
contrast_words            = artifacts['contrast_words']
uncertain_words           = artifacts['uncertain_words']
high_intensity_words      = artifacts['high_intensity_words']
low_intensity_words       = artifacts['low_intensity_words']

vader = SentimentIntensityAnalyzer()




def engineer_features(df):
    df = df.copy()

    # Text
    df['word_count']   = df['journal_text'].apply(lambda x: len(str(x).split()))
    df['text_length']  = df['journal_text'].apply(lambda x: len(str(x)))
    df['has_question'] = df['journal_text'].apply(lambda x: int('?' in str(x)))

    vader_scores = df['journal_text'].apply(
        lambda x: vader.polarity_scores(str(x)))
    df['vader_compound'] = vader_scores.apply(lambda x: x['compound'])
    df['vader_pos']      = vader_scores.apply(lambda x: x['pos'])
    df['vader_neg']      = vader_scores.apply(lambda x: x['neg'])
    df['vader_neu']      = vader_scores.apply(lambda x: x['neu'])

    df['pos_word_count']      = df['journal_text'].apply(
        lambda x: sum(1 for w in positive_words if w in str(x).lower()))
    df['neg_word_count']      = df['journal_text'].apply(
        lambda x: sum(1 for w in negative_words if w in str(x).lower()))
    df['uncertain_word_count']= df['journal_text'].apply(
        lambda x: sum(1 for w in uncertain_words if w in str(x).lower()))
    df['emotion_word_ratio']  = (
        (df['pos_word_count'] - df['neg_word_count']) /
        (df['word_count'] + 1))
    df['has_contrast']   = df['journal_text'].apply(
        lambda x: int(any(w in str(x).lower() for w in contrast_words)))
    df['contrast_count'] = df['journal_text'].apply(
        lambda x: sum(1 for w in contrast_words if w in str(x).lower()))

    # Reflection quality (one-hot)
    rq_dummies = pd.get_dummies(df['reflection_quality'], prefix='rq')
    for col in ['rq_clear', 'rq_vague', 'rq_conflicted']:
        df[col] = rq_dummies[col].astype(int) if col in rq_dummies else 0

    # Ambience (one-hot)
    amb_dummies = pd.get_dummies(df['ambience_type'], prefix='amb')
    for col in ['amb_forest','amb_ocean','amb_rain','amb_cafe','amb_mountain']:
        df[col] = amb_dummies[col].astype(int) if col in amb_dummies else 0

    # Session
    df['is_short_session'] = (df['duration_min'] < 10).astype(int)
    df['duration_log']     = np.log1p(df['duration_min'])

    # Sleep
    df['sleep_deficit']     = (7 - df['sleep_hours']).clip(lower=0)
    df['is_sleep_deprived'] = (df['sleep_hours'] < 6).astype(int)

    # Energy + stress
    df['stress_energy_ratio']     = df['stress_level'] / (df['energy_level'] + 1)
    df['stress_energy_product']   = df['stress_level'] * df['energy_level']
    df['is_low_energy']           = (df['energy_level'] <= 2).astype(int)
    df['is_high_stress']          = (df['stress_level'] >= 4).astype(int)
    df['high_energy_high_stress'] = (
        (df['energy_level'] >= 4) & (df['stress_level'] >= 4)).astype(int)

    # Time (one-hot)
    df['time_of_day'] = df['time_of_day'].replace('early_morning', 'morning')
    time_dummies = pd.get_dummies(df['time_of_day'], prefix='tod')
    for col in ['tod_morning','tod_afternoon','tod_evening','tod_night']:
        df[col] = time_dummies[col].astype(int) if col in time_dummies else 0
    df['is_night']   = (df['time_of_day'] == 'night').astype(int)
    df['is_morning'] = (df['time_of_day'] == 'morning').astype(int)

    # Previous mood
    mood_map = {
        'overwhelmed':0,'restless':1,'mixed':2,
        'neutral':3,'calm':4,'focused':5
    }
    df['prev_mood_enc']    = df['previous_day_mood'].map(mood_map).fillna(2)
    df['is_prev_positive'] = df['previous_day_mood'].isin(
        ['calm','focused']).astype(int)
    df['is_prev_negative'] = df['previous_day_mood'].isin(
        ['overwhelmed','restless']).astype(int)

    pm_dummies = pd.get_dummies(df['previous_day_mood'], prefix='pm')
    for mood in ['overwhelmed','restless','mixed','neutral','calm','focused']:
        col = f'pm_{mood}'
        df[col] = pm_dummies[col].astype(int) if col in pm_dummies else 0

    # Face emotion
    face_map = {
        'tired_face':0,'tense_face':1,'neutral_face':2,
        'calm_face':3,'happy_face':4
    }
    df['face_encoded']  = df['face_emotion_hint'].map(face_map).fillna(2)
    df['is_tired_face'] = (df['face_emotion_hint'] == 'tired_face').astype(int)
    df['is_happy_face'] = (df['face_emotion_hint'] == 'happy_face').astype(int)

    face_dummies = pd.get_dummies(df['face_emotion_hint'], prefix='face')
    for fe in ['tired_face','tense_face','neutral_face','calm_face','happy_face']:
        col = f'face_{fe}'
        df[col] = face_dummies[col].astype(int) if col in face_dummies else 0

    # Interactions
    df['stress_sleep_conflict'] = (
        (df['sleep_hours'] >= 7) & (df['stress_level'] >= 4)).astype(int)
    df['night_low_energy']      = (
        (df['is_night'] == 1) & (df['energy_level'] <= 2)).astype(int)
    df['morning_high_stress']   = (
        (df['is_morning'] == 1) & (df['stress_level'] >= 4)).astype(int)
    df['energy_sleep_combined'] = df['energy_level'] * df['sleep_hours']
    df['face_text_conflict']    = (
        (df['is_happy_face'] == 1) & (df['vader_neg'] > 0.2)).astype(int)
    df['stress_vague_conflict'] = (
        (df['is_high_stress'] == 1) & (df['rq_vague'] == 1)).astype(int)
    df['mood_continuity']       = 0  # no label at inference time

    return df


def add_intensity_features(df):
    df = df.copy()

    df['sentiment_magnitude']  = df['vader_compound'].abs()
    df['sentiment_extremity']  = df['vader_pos'] + df['vader_neg']
    df['exhaustion_signal']    = df['stress_level'] * (6 - df['energy_level'])
    df['activation_signal']    = df['energy_level'] * df['stress_level']
    df['both_extreme']         = (
        (df['stress_level'] >= 4) & (df['energy_level'] >= 4)).astype(int)
    df['both_low']             = (
        (df['stress_level'] <= 2) & (df['energy_level'] <= 2)).astype(int)
    df['stress_deviation']     = (df['stress_level'] - 3).abs()
    df['energy_deviation']     = (df['energy_level'] - 3).abs()
    df['total_deviation']      = df['stress_deviation'] + df['energy_deviation']
    df['sleep_stress_product'] = df['sleep_deficit'] * df['stress_level']

    face_intensity_map = {
        'tired_face':3,'tense_face':4,'neutral_face':1,
        'calm_face':2,'happy_face':3
    }
    df['face_intensity'] = df['face_emotion_hint'].map(
        face_intensity_map).fillna(2)

    df['high_intensity_words'] = df['journal_text'].apply(
        lambda x: sum(1 for w in high_intensity_words if w in str(x).lower()))
    df['low_intensity_words']  = df['journal_text'].apply(
        lambda x: sum(1 for w in low_intensity_words if w in str(x).lower()))
    df['intensity_word_signal']= df['high_intensity_words'] - df['low_intensity_words']
    df['exclamation_count']    = df['journal_text'].apply(
        lambda x: str(x).count('!'))
    df['caps_word_count']      = df['journal_text'].apply(
        lambda x: sum(1 for w in str(x).split() if w.isupper()))

    rq_intensity_map = {'clear':1,'vague':2,'conflicted':3}
    df['rq_intensity_signal'] = df['reflection_quality'].map(
        rq_intensity_map).fillna(2)

    return df


def predict_intensity_hybrid(state, stress, energy):
    stress = int(stress)
    energy = int(energy)

    mask = (
        (intensity_lookup['emotional_state'] == state) &
        (intensity_lookup['stress_level']    == stress) &
        (intensity_lookup['energy_level']    == energy)
    )
    exact = intensity_lookup[mask]
    if len(exact) > 0 and exact.iloc[0]['n_samples'] >= 3:
        val = exact.iloc[0]['intensity_mean']
        return int(np.clip(round(val), 1, 5)), 'exact'

    key = (state, stress)
    if key in intensity_by_state_stress.index:
        val = intensity_by_state_stress[key]
        return int(np.clip(round(val), 1, 5)), 'state_stress'

    if state in intensity_by_state.index:
        val = intensity_by_state[state]
        return int(np.clip(round(val), 1, 5)), 'state_only'

    return int(round(global_intensity_mean)), 'global_mean'




def decision_engine(state, intensity, stress, energy, time_of_day):
    # What to do
    if state == 'overwhelmed' and intensity >= 4:
        what = 'rest'
    elif state == 'overwhelmed':
        what = 'grounding'
    elif state == 'restless' and stress >= 4:
        what = 'box_breathing'
    elif state == 'restless':
        what = 'journaling'
    elif state == 'focused' and energy >= 3:
        what = 'deep_work'
    elif state == 'focused':
        what = 'light_planning'
    elif state == 'calm' and energy >= 3:
        what = 'light_planning'
    elif state == 'calm':
        what = 'rest'
    elif state == 'mixed':
        what = 'journaling'
    elif state == 'neutral':
        what = 'movement'
    else:
        what = 'pause'

    # When to do it
    if intensity >= 4 or stress >= 4:
        when = 'now'
    elif time_of_day == 'night' and intensity <= 2:
        when = 'tomorrow_morning'
    elif time_of_day in ('morning', 'early_morning'):
        when = 'within_15_min' if intensity <= 2 else 'now'
    elif time_of_day == 'afternoon':
        when = 'later_today' if intensity <= 2 else 'within_15_min'
    elif time_of_day == 'evening':
        when = 'tonight'
    elif time_of_day == 'night':
        when = 'tomorrow_morning'
    else:
        when = 'within_15_min'

    return what, when


def predict(
    journal_text,
    ambience_type,
    duration_min,
    sleep_hours,
    energy_level,
    stress_level,
    time_of_day,
    previous_day_mood,
    face_emotion_hint,
    reflection_quality
):
    """
    Run full prediction pipeline for a single user input.
    Returns a dict with all prediction outputs.
    """
    # Build single-row DataFrame
    row = pd.DataFrame([{
        'journal_text'      : journal_text,
        'ambience_type'     : ambience_type,
        'duration_min'      : float(duration_min),
        'sleep_hours'       : float(sleep_hours),
        'energy_level'      : int(energy_level),
        'stress_level'      : int(stress_level),
        'time_of_day'       : time_of_day,
        'previous_day_mood' : previous_day_mood,
        'face_emotion_hint' : face_emotion_hint,
        'reflection_quality': reflection_quality,
        'text_length'       : len(str(journal_text)),
    }])

    # Feature engineering
    row = engineer_features(row)
    row = add_intensity_features(row)

    # Build feature matrices
    tfidf_vec_state = tfidf_state.transform([journal_text])
    tfidf_vec_int   = tfidf_intensity.transform([journal_text])

    meta_vals     = row[meta_cols].fillna(0).values
    int_meta_vals = row[intensity_meta_cols].fillna(0).values

    X_state = sp.hstack([tfidf_vec_state, sp.csr_matrix(meta_vals)])
    X_int   = sp.hstack([tfidf_vec_int,   sp.csr_matrix(int_meta_vals)])

    # Predict emotional state
    state_encoded    = model_state.predict(X_state)[0]
    predicted_state  = le_state.inverse_transform([state_encoded])[0]
    proba            = model_state.predict_proba(X_state)[0]
    confidence       = float(proba.max())
    all_proba        = {
        cls: round(float(p), 3)
        for cls, p in zip(le_state.classes_, proba)
    }

    # Predict intensity
    predicted_intensity, intensity_method = predict_intensity_hybrid(
        predicted_state, stress_level, energy_level)

    # Uncertainty flag
    word_count     = len(str(journal_text).split())
    uncertain_flag = int(confidence < 0.5 or word_count < 5)

    # Decision engine
    what_to_do, when_to_do = decision_engine(
        predicted_state, predicted_intensity,
        int(stress_level), int(energy_level), time_of_day)

    return {
        'predicted_state'    : predicted_state,
        'predicted_intensity': predicted_intensity,
        'confidence'         : round(confidence, 3),
        'uncertain_flag'     : uncertain_flag,
        'what_to_do'         : what_to_do,
        'when_to_do'         : when_to_do,
        'all_probabilities'  : all_proba,
        'intensity_method'   : intensity_method,
        'word_count'         : word_count,
    }