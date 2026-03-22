# app.py

from flask import Flask, request, jsonify, render_template
from inference import predict

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.get_json()

        # Validate required fields
        required = [
            'journal_text', 'ambience_type', 'duration_min',
            'sleep_hours', 'energy_level', 'stress_level',
            'time_of_day', 'previous_day_mood',
            'face_emotion_hint', 'reflection_quality'
        ]
        missing = [f for f in required if f not in data or data[f] == '']
        if missing:
            return jsonify({
                'error': f'Missing fields: {", ".join(missing)}'
            }), 400

        result = predict(
            journal_text      = data['journal_text'],
            ambience_type     = data['ambience_type'],
            duration_min      = data['duration_min'],
            sleep_hours       = data['sleep_hours'],
            energy_level      = data['energy_level'],
            stress_level      = data['stress_level'],
            time_of_day       = data['time_of_day'],
            previous_day_mood = data['previous_day_mood'],
            face_emotion_hint = data['face_emotion_hint'],
            reflection_quality= data['reflection_quality'],
        )
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)