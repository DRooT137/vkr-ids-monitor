# ============================================================
#  app_flask.py — Flask backend для IDS Monitor
#  Запуск:
#    python app_flask.py                           — без захвата
#    sudo $(which python) app_flask.py             — С захватом трафика
# Выбор моделей через переменную окружения
# По умолчанию — IP-зависимые (как раньше)
# Установить IDS_MODELS=invariant для IP-инвариантных моделей
# ============================================================

import os
import json
import time
import queue
import threading
from pathlib import Path
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, jsonify, request, send_from_directory

import warnings
warnings.filterwarnings('ignore')

# Опциональный импорт Scapy
try:
    from live_capture import FlowCollector, list_interfaces, SCAPY_AVAILABLE
except ImportError:
    SCAPY_AVAILABLE = False
    list_interfaces = lambda: []

# ============================================================
# СОЗДАЁМ FLASK-ПРИЛОЖЕНИЕ
# ============================================================
app = Flask(__name__, static_folder='static', template_folder='templates')

# ============================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ============================================================
print("Загружаю модели...")
import xgboost as xgb
import tensorflow as tf

MODELS_DIR = Path('/home/lex/Загрузки/vkr/models_ip_invariant')
print(f"📡 Режим: IP-INVARIANT (87 признаков)")

if not MODELS_DIR.exists():
    print(f"❌ Папка {MODELS_DIR}/ не найдена!")
    print(f"   Запусти: python save_models.py  (для standard)")
    print(f"   Или:     python train_ip_invariant.py  (для invariant)")
    exit(1)

MODELS = {
    'scaler':   joblib.load(MODELS_DIR / 'scaler.pkl'),
    'features': joblib.load(MODELS_DIR / 'features.pkl'),
    'rf':       joblib.load(MODELS_DIR / 'random_forest.pkl'),
}

xgb_m = xgb.XGBClassifier()
xgb_m.load_model(str(MODELS_DIR / 'xgboost.json'))
MODELS['xgb'] = xgb_m

MODELS['ae']        = tf.keras.models.load_model(MODELS_DIR / 'autoencoder.keras',
                                                   compile=False)
MODELS['ae_meta']   = joblib.load(MODELS_DIR / 'autoencoder_meta.pkl')
MODELS['lstm']      = tf.keras.models.load_model(MODELS_DIR / 'lstm.keras',
                                                   compile=False)
MODELS['lstm_meta'] = joblib.load(MODELS_DIR / 'lstm_meta.pkl')

# Тестовые данные для симуляции
TEST_DATA = pd.read_csv(MODELS_DIR / 'test_sample.csv')
print(f"✅ Загружено {len(MODELS['features'])} признаков, "
      f"тестовых записей: {len(TEST_DATA):,}")

# ============================================================
# СОСТОЯНИЕ ПРИЛОЖЕНИЯ
# ============================================================
class AppState:
    def __init__(self):
        self.live_collector = None
        self.live_thread    = None
        self.is_live        = False
        self.flow_queue     = queue.Queue(maxsize=2000)
        self.live_history   = deque(maxlen=500)
        self.sim_history    = deque(maxlen=500)
        self.sim_idx        = 0
        self.lock           = threading.Lock()

state = AppState()


# ============================================================
# ПРЕДСКАЗАНИЯ
# ============================================================
def predict_all(X, use_rf=True, use_xgb=True, use_ae=True, use_lstm=True):
    """Запускает все выбранные модели и возвращает predictions."""
    results = {}

    if use_rf:
        proba = MODELS['rf'].predict_proba(X)[:, 1]
        results['RF'] = (proba, (proba > 0.5).astype(int))

    if use_xgb:
        proba = MODELS['xgb'].predict_proba(X)[:, 1]
        results['XGB'] = (proba, (proba > 0.5).astype(int))

    if use_ae:
        pred = MODELS['ae'].predict(X, verbose=0)
        errors = np.mean(np.square(X - pred), axis=1)
        thr = MODELS['ae_meta']['threshold']
        results['AE'] = (errors, (errors > thr).astype(int))

    if use_lstm:
        seq_len = MODELS['lstm_meta']['seq_len']
        thr     = MODELS['lstm_meta']['threshold']
        if len(X) >= seq_len:
            Xs = np.array([X[i:i+seq_len]
                            for i in range(len(X) - seq_len + 1)])
            proba = MODELS['lstm'].predict(Xs, verbose=0).flatten()
            if len(proba) < len(X):
                proba = np.concatenate([proba,
                                         [proba[-1]] * (len(X) - len(proba))])
        else:
            X_pad = np.vstack([X] + [X[-1:]] * (seq_len - len(X) + 1))
            Xs = np.array([X_pad[i:i+seq_len]
                            for i in range(len(X_pad) - seq_len + 1)])
            proba = MODELS['lstm'].predict(Xs, verbose=0).flatten()
            proba = (proba[:len(X)] if len(proba) >= len(X)
                     else np.concatenate(
                         [proba, [proba[-1]] * (len(X) - len(proba))]))
        results['LSTM'] = (proba, (proba > thr).astype(int))

    return results


# ============================================================
# API ENDPOINTS
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/favicon.ico')
def favicon():
    return '', 204


@app.route('/api/status')
def api_status():
    """Статус приложения."""
    return jsonify({
        'scapy_available':  SCAPY_AVAILABLE,
        'is_root':          (hasattr(os, 'geteuid') and os.geteuid() == 0)
                            if hasattr(os, 'geteuid') else False,
        'interfaces':       list_interfaces() if SCAPY_AVAILABLE else [],
        'is_live':          state.is_live,
        'features_count':   len(MODELS['features']),
        'test_data_size':   len(TEST_DATA),
        'ae_threshold':     float(MODELS['ae_meta']['threshold']),
        'lstm_threshold':   float(MODELS['lstm_meta']['threshold']),
    })


# ─── LIVE CAPTURE ────────────────────────────────────────────

@app.route('/api/live/start', methods=['POST'])
def api_live_start():
    """Запуск захвата трафика."""
    if not SCAPY_AVAILABLE:
        return jsonify({'error': 'Scapy не установлен'}), 400

    if state.is_live:
        return jsonify({'error': 'Захват уже идёт'}), 400

    data = request.get_json() or {}
    iface = data.get('interface')
    if iface == 'all' or not iface:
        iface = None

    with state.lock:
        state.live_history.clear()
        while not state.flow_queue.empty():
            try: state.flow_queue.get_nowait()
            except queue.Empty: break

        def on_flow_ready(flow, features):
            try:
                state.flow_queue.put_nowait({
                    'time':  datetime.now().strftime('%H:%M:%S'),
                    'src':   f"{flow.src_ip}:{flow.src_port}",
                    'dst':   f"{flow.dst_ip}:{flow.dst_port}",
                    'proto': flow.protocol,
                    'features': features,
                })
            except queue.Full:
                pass

        collector = FlowCollector(on_flow_ready=on_flow_ready)
        state.live_collector = collector

        thread = threading.Thread(
            target=lambda: collector.start(interface=iface), daemon=True)
        thread.start()
        state.live_thread = thread
        state.is_live = True

    return jsonify({'success': True, 'interface': iface or 'all'})


@app.route('/api/live/stop', methods=['POST'])
def api_live_stop():
    """Остановка захвата."""
    if state.live_collector:
        state.live_collector.stop()
    state.is_live = False
    return jsonify({'success': True})


@app.route('/api/live/poll')
def api_live_poll():
    """Опрос — обработка накопившихся потоков."""
    new_flows = []
    try:
        while len(new_flows) < 50:
            new_flows.append(state.flow_queue.get_nowait())
    except queue.Empty:
        pass

    # Параметры моделей из URL
    use_rf   = request.args.get('rf',   'true') == 'true'
    use_xgb  = request.args.get('xgb',  'true') == 'true'
    use_ae   = request.args.get('ae',   'true') == 'true'
    use_lstm = request.args.get('lstm', 'true') == 'true'

    if new_flows:
        batch = [[f['features'].get(c, 0) for c in MODELS['features']]
                 for f in new_flows]
        X = np.nan_to_num(np.array(batch, dtype=np.float32),
                            nan=0.0, posinf=0.0, neginf=0.0)
        X_scaled = MODELS['scaler'].transform(X)

        preds = predict_all(X_scaled, use_rf, use_xgb, use_ae, use_lstm)

        if preds:
            votes = np.array([p[1] for p in preds.values()])
            ensemble = (votes.mean(axis=0) >= 0.5).astype(int)
        else:
            ensemble = np.zeros(len(new_flows), dtype=int)

        with state.lock:
            for i, f in enumerate(new_flows):
                entry = {
                    'time': f['time'], 'src': f['src'], 'dst': f['dst'],
                    'proto': f['proto'], 'ensemble': int(ensemble[i]),
                }
                for n, (_, p) in preds.items():
                    entry[n] = int(p[i])
                state.live_history.append(entry)

    # Возвращаем текущее состояние
    history = list(state.live_history)
    total = len(history)
    attacks = sum(1 for h in history if h['ensemble'] == 1)
    packets = state.live_collector.packet_count if state.live_collector else 0
    active = len(state.live_collector.flows) if state.live_collector else 0

    return jsonify({
        'is_live':    state.is_live,
        'new_count':  len(new_flows),
        'total':      total,
        'attacks':    attacks,
        'packets':    packets,
        'active':     active,
        'rate':       round(attacks / max(total, 1) * 100, 1),
        'history':    history[-100:],   # последние 100 для UI
    })


# ─── СИМУЛЯЦИЯ ────────────────────────────────────────────────

@app.route('/api/sim/step', methods=['POST'])
def api_sim_step():
    """Один шаг симуляции — обрабатываем N записей."""
    data = request.get_json() or {}
    batch = int(data.get('batch', 10))
    use_rf   = data.get('rf',   True)
    use_xgb  = data.get('xgb',  True)
    use_ae   = data.get('ae',   True)
    use_lstm = data.get('lstm', True)

    rows = []
    for _ in range(batch):
        if state.sim_idx >= len(TEST_DATA):
            state.sim_idx = 0
        rows.append(TEST_DATA.iloc[state.sim_idx])
        state.sim_idx += 1

    df_batch = pd.DataFrame(rows)
    X = df_batch[MODELS['features']].values.astype(np.float32)
    y_true = df_batch['label'].values

    preds = predict_all(X, use_rf, use_xgb, use_ae, use_lstm)

    if preds:
        votes = np.array([p[1] for p in preds.values()])
        ensemble = (votes.mean(axis=0) >= 0.5).astype(int)
    else:
        ensemble = np.zeros(len(X), dtype=int)

    with state.lock:
        for i in range(len(X)):
            entry = {
                'time': datetime.now().strftime('%H:%M:%S'),
                'true': int(y_true[i]),
                'ensemble': int(ensemble[i]),
            }
            for n, (_, p) in preds.items():
                entry[n] = int(p[i])
            state.sim_history.append(entry)

    history = list(state.sim_history)
    total = len(history)
    attacks = sum(1 for h in history if h['ensemble'] == 1)
    fp = sum(1 for h in history if h['ensemble']==1 and h.get('true')==0)
    tn = sum(1 for h in history if h.get('true') == 0)

    return jsonify({
        'total':   total,
        'attacks': attacks,
        'rate':    round(attacks / max(total, 1) * 100, 1),
        'fpr':     round(fp / max(tn, 1) * 100, 1),
        'history': history[-100:],
    })


@app.route('/api/sim/reset', methods=['POST'])
def api_sim_reset():
    """Сброс симуляции."""
    with state.lock:
        state.sim_history.clear()
        state.sim_idx = 0
    return jsonify({'success': True})


# ─── СРАВНЕНИЕ МОДЕЛЕЙ ───────────────────────────────────────

@app.route('/api/compare', methods=['POST'])
def api_compare():
    """Запуск сравнения на N тестовых записях."""
    from sklearn.metrics import f1_score, roc_auc_score

    data = request.get_json() or {}
    n = int(data.get('n', 1000))
    use_rf   = data.get('rf',   True)
    use_xgb  = data.get('xgb',  True)
    use_ae   = data.get('ae',   True)
    use_lstm = data.get('lstm', True)

    sample = TEST_DATA.iloc[:n]
    X = sample[MODELS['features']].values.astype(np.float32)
    y_true = sample['label'].values

    preds = predict_all(X, use_rf, use_xgb, use_ae, use_lstm)

    name_map = {'RF':'Random Forest','XGB':'XGBoost',
                 'AE':'Autoencoder','LSTM':'LSTM'}
    results = []
    for name, (score, pred) in preds.items():
        fp = int(((pred==1) & (y_true==0)).sum())
        tn = int((y_true==0).sum())
        results.append({
            'model': name_map[name],
            'f1':    round(float(f1_score(y_true, pred)), 4),
            'auc':   round(float(roc_auc_score(y_true, score)), 4),
            'fpr':   round(fp / max(tn, 1), 4),
        })

    return jsonify({'results': results, 'n': n})


# ─── ИНЖЕКТОР АТАК (для демонстрации на защите) ─────────────

@app.route('/api/inject', methods=['POST'])
def api_inject():
    """
    Принимает готовые признаки потоков и пропускает через все модели.
    Используется скриптом inject_cicids_attacks.py для имитации атак
    статистически идентичных CICIDS 2018.
    """
    data = request.get_json()
    flows = data.get('flows', [])
    attack_name = data.get('attack_name', 'Unknown')

    if not flows:
        return jsonify({'error': 'Нет потоков'}), 400

    batch = []
    for f in flows:
        row = [f['features'].get(c, 0) for c in MODELS['features']]
        batch.append(row)

    X = np.nan_to_num(np.array(batch, dtype=np.float32),
                       nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = MODELS['scaler'].transform(X)

    preds = predict_all(X_scaled, True, True, True, True)

    if preds:
        votes = np.array([p[1] for p in preds.values()])
        ensemble = (votes.mean(axis=0) >= 0.5).astype(int)
    else:
        ensemble = np.zeros(len(flows), dtype=int)

    detected = 0
    with state.lock:
        for i, f in enumerate(flows):
            entry = {
                'time':  datetime.now().strftime('%H:%M:%S'),
                'src':   f"{f['src']}:{f.get('src_port', 0)}",
                'dst':   f['dst'],
                'proto': f.get('proto', 6),
                'ensemble': int(ensemble[i]),
            }
            for n, (_, p) in preds.items():
                entry[n] = int(p[i])
            state.live_history.append(entry)
            if ensemble[i] == 1:
                detected += 1

    return jsonify({
        'total':    len(flows),
        'detected': int(detected),
        'attack':   attack_name,
    })


# ─── ЗАГРУЗКА ФАЙЛА ──────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def api_upload():
    """Анализ загруженного CSV."""
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не передан'}), 400

    file = request.files['file']
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({'error': f'Ошибка чтения: {e}'}), 400

    df.columns = df.columns.str.strip()
    available = [c for c in MODELS['features'] if c in df.columns]

    if len(available) < len(MODELS['features']) * 0.5:
        return jsonify({
            'error': f'Найдено {len(available)}/{len(MODELS["features"])} признаков'
        }), 400

    X_in = pd.DataFrame(0.0, index=df.index, columns=MODELS['features'])
    for c in available:
        X_in[c] = pd.to_numeric(df[c], errors='coerce')
    X_in = X_in.replace([np.inf, -np.inf], np.nan).fillna(0)

    X_scaled = MODELS['scaler'].transform(X_in.values.astype(np.float32))

    use_rf   = request.form.get('rf',   'true') == 'true'
    use_xgb  = request.form.get('xgb',  'true') == 'true'
    use_ae   = request.form.get('ae',   'true') == 'true'
    use_lstm = request.form.get('lstm', 'true') == 'true'

    preds = predict_all(X_scaled, use_rf, use_xgb, use_ae, use_lstm)

    name_map = {'RF':'Random Forest','XGB':'XGBoost',
                 'AE':'Autoencoder','LSTM':'LSTM'}
    model_results = {}
    for name, (_, pred) in preds.items():
        model_results[name_map[name]] = {
            'attacks': int(pred.sum()),
            'percent': round(float(pred.sum()) / len(pred) * 100, 2),
        }

    if preds:
        votes = np.array([p[1] for p in preds.values()])
        ensemble = (votes.mean(axis=0) > 0.5).astype(int)
    else:
        ensemble = np.zeros(len(X_scaled), dtype=int)

    return jsonify({
        'rows':          len(df),
        'features_found': len(available),
        'features_total': len(MODELS['features']),
        'models':         model_results,
        'ensemble': {
            'attacks': int(ensemble.sum()),
            'percent': round(float(ensemble.sum()) / len(ensemble) * 100, 2),
        }
    })


# ============================================================
# ЗАПУСК
# ============================================================
if __name__ == '__main__':
    print(f"\n{'='*55}")
    print(f"  🛡️  IDS Monitor Flask Backend")
    print(f"{'='*55}")
    print(f"  Scapy:    {'✅ ДА' if SCAPY_AVAILABLE else '❌ НЕТ'}")
    print(f"  Root:     {'✅ ДА' if hasattr(os, 'geteuid') and os.geteuid()==0 else '❌ НЕТ (для live нужен sudo)'}")
    print(f"  Адрес:    http://127.0.0.1:5000")
    print(f"{'='*55}\n")

    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
