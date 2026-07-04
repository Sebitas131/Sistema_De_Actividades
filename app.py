# ================================================================
#  ESP32 + MPU6050 — Reconocimiento de Actividades Físicas
#  Servidor Flask con datos en tiempo real (Server-Sent Events)
#
#  Instalación:
#    pip install flask numpy scikit-learn
#
#  Uso:
#    python app.py
#    Abrir en el navegador: http://127.0.0.1:5000
# ================================================================

import numpy as np
import json
import time
import os
from flask import Flask, render_template, jsonify, Response, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

app = Flask(__name__)

# ── Parámetros del sensor ──────────────────────────────────────
FS      = 100   # Hz — frecuencia de muestreo MPU6050
WINDOW  = 100   # muestras por ventana (1 segundo)
N_TRAIN = 300   # ventanas por clase para entrenar
CLASES  = ['sentado', 'caminando', 'corriendo']

# Estado global de la simulación
estado = {
    'actividad': 'sentado',
    'corriendo': False,
    'calorias': 0.0,   # kcal acumuladas desde que arrancó el servidor
    'pasos': 0,        # pasos acumulados desde que arrancó el servidor
    'inicio': time.time(),
}

# ── Rangos de referencia (prototipo, no son datos médicos reales) ──
RANGO_BPM = {
    'sentado':   (62, 78),
    'caminando': (85, 115),
    'corriendo': (125, 165),
}
RANGO_KCAL_MIN = {          # kcal quemadas por minuto
    'sentado':   (1.0, 1.5),
    'caminando': (4.0, 5.5),
    'corriendo': (9.5, 13.0),
}
RANGO_PASOS_SEG = {         # pasos por segundo
    'sentado':   (0.0, 0.0),
    'caminando': (1.6, 2.0),
    'corriendo': (2.6, 3.2),
}

def generar_bpm(actividad):
    lo, hi = RANGO_BPM[actividad]
    return int(np.random.uniform(lo, hi))

def generar_tasa_calorica(actividad):
    lo, hi = RANGO_KCAL_MIN[actividad]
    return float(np.random.uniform(lo, hi))

def generar_pasos_seg(actividad):
    lo, hi = RANGO_PASOS_SEG[actividad]
    return float(np.random.uniform(lo, hi)) if hi > 0 else 0.0

def zona_frecuencia(bpm):
    if bpm < 80:
        return 'Reposo'
    elif bpm < 120:
        return 'Moderada'
    else:
        return 'Intensa'


# ═══════════════════════════════════════════════════════════════
#  SIMULADORES DE SEÑAL MPU6050
# ═══════════════════════════════════════════════════════════════

def señal_sentado(n):
    t = np.linspace(0, n / FS, n)
    return {
        'ax': np.random.normal(0.00, 0.02, n),
        'ay': np.random.normal(0.00, 0.02, n),
        'az': np.random.normal(1.00, 0.03, n),
        'gx': np.random.normal(0.0,  1.5,  n),
        'gy': np.random.normal(0.0,  1.5,  n),
        'gz': np.random.normal(0.0,  1.0,  n),
    }

def señal_caminando(n):
    t = np.linspace(0, n / FS, n)
    f = 2.0
    return {
        'ax': 0.30 * np.sin(2*np.pi*f*t) + np.random.normal(0, 0.10, n),
        'ay': 0.15 * np.sin(2*np.pi*f*t) + np.random.normal(0, 0.08, n),
        'az': 0.90 + 0.25 * np.sin(2*np.pi*f*t) + np.random.normal(0, 0.09, n),
        'gx': 8.0  * np.sin(2*np.pi*f*t) + np.random.normal(0, 5.0,  n),
        'gy': 6.0  * np.sin(2*np.pi*f*t) + np.random.normal(0, 4.0,  n),
        'gz': np.random.normal(0, 3.0, n),
    }

def señal_corriendo(n):
    t = np.linspace(0, n / FS, n)
    f = 3.0
    return {
        'ax': 0.90 * np.sin(2*np.pi*f*t) + np.random.normal(0, 0.25, n),
        'ay': 0.45 * np.sin(2*np.pi*f*t) + np.random.normal(0, 0.20, n),
        'az': 0.80 + 0.70 * np.abs(np.sin(2*np.pi*f*t)) + np.random.normal(0, 0.22, n),
        'gx': 22.0 * np.sin(2*np.pi*f*t) + np.random.normal(0, 12.0, n),
        'gy': 18.0 * np.sin(2*np.pi*f*t) + np.random.normal(0, 10.0, n),
        'gz': np.random.normal(0, 8.0, n),
    }

SIMULADORES = {
    'sentado':   señal_sentado,
    'caminando': señal_caminando,
    'corriendo': señal_corriendo,
}


# ═══════════════════════════════════════════════════════════════
#  FEATURES Y ENTRENAMIENTO
# ═══════════════════════════════════════════════════════════════

def extraer_features(v):
    feats = []
    for eje in ['ax', 'ay', 'az', 'gx', 'gy', 'gz']:
        s = v[eje]
        feats += [float(np.mean(s)), float(np.std(s)), float(np.max(s) - np.min(s))]
    mag = np.sqrt(v['ax']**2 + v['ay']**2 + v['az']**2)
    feats += [float(np.mean(mag)), float(np.std(mag)), float(np.max(mag))]
    return np.array(feats)

def entrenar():
    print("Entrenando modelos ML...")
    X, y = [], []
    for label, nombre in enumerate(CLASES):
        for _ in range(N_TRAIN):
            X.append(extraer_features(SIMULADORES[nombre](WINDOW)))
            y.append(label)
        print(f"  ✓ '{nombre}'")
    X, y = np.array(X), np.array(y)
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    rf  = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')
    nn  = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                        max_iter=500, random_state=42, early_stopping=True)
    rf.fit(Xs, y);  print("  ✓ Random Forest")
    knn.fit(Xs, y); print("  ✓ KNN")
    nn.fit(Xs, y);  print("  ✓ Red Neuronal")
    print("Listo — abrí http://127.0.0.1:5000\n")
    return rf, knn, nn, sc

# Entrenar al iniciar
rf_model, knn_model, nn_model, scaler = entrenar()


# ═══════════════════════════════════════════════════════════════
#  RUTAS FLASK
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/cambiar_actividad', methods=['POST'])
def cambiar_actividad():
    data = request.get_json()
    estado['actividad'] = data.get('actividad', 'sentado')
    return jsonify({'ok': True, 'actividad': estado['actividad']})

@app.route('/stream')
def stream():
    """Server-Sent Events — envía una lectura nueva cada 800ms."""
    def generar():
        lectura = 0
        while True:
            actividad = estado['actividad']
            ventana   = SIMULADORES[actividad](WINDOW)
            feats     = extraer_features(ventana).reshape(1, -1)
            feats_s   = scaler.transform(feats)

            pred_rf  = int(rf_model.predict(feats_s)[0])
            conf_rf  = float(rf_model.predict_proba(feats_s)[0][pred_rf])

            pred_knn = int(knn_model.predict(feats_s)[0])
            conf_knn = float(knn_model.predict_proba(feats_s)[0][pred_knn])

            pred_nn  = int(nn_model.predict(feats_s)[0])
            conf_nn  = float(nn_model.predict_proba(feats_s)[0][pred_nn])

            # ── Datos vitales simulados a partir de la actividad detectada ──
            intervalo = 0.8  # segundos entre lecturas (coincide con time.sleep)

            bpm       = generar_bpm(actividad)
            kcal_rate = generar_tasa_calorica(actividad)          # kcal/min
            estado['calorias'] += kcal_rate * (intervalo / 60.0)

            pasos_seg = generar_pasos_seg(actividad)
            estado['pasos'] += int(round(pasos_seg * intervalo))

            tiempo_activo = int(time.time() - estado['inicio'])

            payload = {
                'lectura':      lectura,
                'actividad':    actividad,
                'bpm':          bpm,
                'zona_fc':      zona_frecuencia(bpm),
                'kcal_rate':    round(kcal_rate, 2),
                'kcal_total':   round(estado['calorias'], 1),
                'pasos_total':  estado['pasos'],
                'tiempo_activo': tiempo_activo,
                'rf_pred':   pred_rf,
                'rf_conf':   round(conf_rf * 100, 1),
                'knn_pred':  pred_knn,
                'knn_conf':  round(conf_knn * 100, 1),
                'nn_pred':   pred_nn,
                'nn_conf':   round(conf_nn * 100, 1),
            }
            yield f"data: {json.dumps(payload)}\n\n"
            lectura += 1
            time.sleep(intervalo)

    return Response(generar(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache',
                             'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))

    app.run(
        host='0.0.0.0',
        port=port,
        debug=False,
        threaded=True
    )
