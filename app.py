# ============================================================
#  app.py — Streamlit Web Dashboard
#  ИСПРАВЛЕНО: используется st_autorefresh вместо while-цикла
#
#  Запуск:
#    streamlit run app.py                              — без захвата
#    sudo $(which python) -m streamlit run app.py      — С захватом
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from collections import deque
from datetime import datetime
import threading
import queue
import warnings
warnings.filterwarnings('ignore')

# Автообновление страницы (заменяет while-цикл)
from streamlit_autorefresh import st_autorefresh

try:
    from live_capture import FlowCollector, list_interfaces, SCAPY_AVAILABLE
except ImportError:
    SCAPY_AVAILABLE = False

st.set_page_config(page_title="IDS Monitor",
                    page_icon="🛡️", layout="wide",
                    initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stMetric { background: #f8f9fa; padding: 1rem; border-radius: 8px;
                border-left: 4px solid #2E86AB; }
    .live-badge { background: #E84855; color: white; padding: 4px 12px;
                  border-radius: 12px; font-size: 12px; font-weight: bold;
                  animation: pulse 1.5s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:.6;} }
    h1 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# ============================================================
@st.cache_resource
def load_models():
    import xgboost as xgb
    import tensorflow as tf
    md = Path('models')
    if not md.exists():
        return None
    m = {
        'scaler':    joblib.load(md / 'scaler.pkl'),
        'features':  joblib.load(md / 'features.pkl'),
        'rf':        joblib.load(md / 'random_forest.pkl'),
    }
    xgb_m = xgb.XGBClassifier()
    xgb_m.load_model(str(md / 'xgboost.json'))
    m['xgb'] = xgb_m
    m['ae']        = tf.keras.models.load_model(md / 'autoencoder.keras',
                                                  compile=False)
    m['ae_meta']   = joblib.load(md / 'autoencoder_meta.pkl')
    m['lstm']      = tf.keras.models.load_model(md / 'lstm.keras',
                                                  compile=False)
    m['lstm_meta'] = joblib.load(md / 'lstm_meta.pkl')
    return m


@st.cache_data
def load_test_sample():
    p = Path('models/test_sample.csv')
    return pd.read_csv(p) if p.exists() else None


def predict_all(X, models, use_rf, use_xgb, use_ae, use_lstm):
    results = {}
    if use_rf:
        proba = models['rf'].predict_proba(X)[:, 1]
        results['RF'] = (proba, (proba > 0.5).astype(int))
    if use_xgb:
        proba = models['xgb'].predict_proba(X)[:, 1]
        results['XGB'] = (proba, (proba > 0.5).astype(int))
    if use_ae:
        pred = models['ae'].predict(X, verbose=0)
        errors = np.mean(np.square(X - pred), axis=1)
        results['AE'] = (errors,
                          (errors > models['ae_meta']['threshold']).astype(int))
    if use_lstm:
        sl = models['lstm_meta']['seq_len']
        if len(X) >= sl:
            Xs = np.array([X[i:i+sl] for i in range(len(X) - sl + 1)])
        else:
            Xp = np.vstack([X] + [X[-1:]] * (sl - len(X) + 1))
            Xs = np.array([Xp[i:i+sl] for i in range(len(Xp) - sl + 1)])
        proba = models['lstm'].predict(Xs, verbose=0).flatten()
        if len(proba) < len(X):
            proba = np.concatenate([proba,
                                     [proba[-1]] * (len(X) - len(proba))])
        proba = proba[:len(X)]
        results['LSTM'] = (proba,
                            (proba > models['lstm_meta']['threshold']).astype(int))
    return results


# ============================================================
# ИНИЦИАЛИЗАЦИЯ
# ============================================================
defaults = {
    'history':         deque(maxlen=500),
    'live_history':    deque(maxlen=500),
    'is_streaming':    False,
    'sim_running':     False,
    'current_idx':     0,
    'flow_queue':      queue.Queue(maxsize=1000),
    'live_collector':  None,
    'live_thread':     None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


models = load_models()
if models is None:
    st.error("⚠️ Модели не найдены! Запусти: `python save_models.py`")
    st.stop()


st.title("🛡️ IDS Monitor")
st.markdown("*Обнаружение аномалий в сетевом трафике*")
st.markdown("---")


# ============================================================
# БОКОВАЯ ПАНЕЛЬ
# ============================================================
with st.sidebar:
    st.header("⚙️ Настройки")
    mode = st.radio(
        "Режим:",
        ["🌐 Live Capture",
         "📊 Симуляция",
         "📁 Загрузка файла",
         "🔬 Сравнение моделей",
         "📈 Статистика"],
        index=1
    )

    st.markdown("---")
    st.subheader("🤖 Модели")
    use_rf   = st.checkbox("Random Forest", value=True)
    use_xgb  = st.checkbox("XGBoost",       value=True)
    use_ae   = st.checkbox("Autoencoder",   value=True)
    use_lstm = st.checkbox("LSTM",          value=True)


# ============================================================
# 🌐 LIVE CAPTURE — обновление через st_autorefresh
# ============================================================
if mode == "🌐 Live Capture":
    st.subheader("🌐 Захват трафика в реальном времени")

    if not SCAPY_AVAILABLE:
        st.error("❌ Scapy не установлен. `pip install scapy`")
        st.stop()

    import os
    if hasattr(os, 'geteuid') and os.geteuid() != 0:
        st.warning("⚠️ Нет прав root. Запусти: "
                    "`sudo $(which python) -m streamlit run app.py`")

    try:
        interfaces = list_interfaces()
    except Exception:
        interfaces = []

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        selected_iface = st.selectbox("Интерфейс:",
                                        ["Все интерфейсы"] + interfaces)
    with col2:
        if st.button("▶️ Старт",
                     disabled=st.session_state.is_streaming,
                     use_container_width=True):
            st.session_state.live_history.clear()
            while not st.session_state.flow_queue.empty():
                try: st.session_state.flow_queue.get_nowait()
                except queue.Empty: break

            flow_q = st.session_state.flow_queue

            def on_flow(flow, features):
                try:
                    flow_q.put_nowait({
                        'time':  datetime.now().strftime('%H:%M:%S'),
                        'src':   f"{flow.src_ip}:{flow.src_port}",
                        'dst':   f"{flow.dst_ip}:{flow.dst_port}",
                        'proto': flow.protocol,
                        'features': features,
                    })
                except queue.Full:
                    pass

            collector = FlowCollector(on_flow_ready=on_flow)
            st.session_state.live_collector = collector
            iface = (None if selected_iface == "Все интерфейсы"
                      else selected_iface)
            t = threading.Thread(
                target=lambda: collector.start(interface=iface),
                daemon=True)
            t.start()
            st.session_state.live_thread = t
            st.session_state.is_streaming = True
            st.rerun()

    with col3:
        if st.button("⏹ Стоп",
                     disabled=not st.session_state.is_streaming,
                     use_container_width=True):
            if st.session_state.live_collector:
                st.session_state.live_collector.stop()
            st.session_state.is_streaming = False
            st.rerun()

    # 🔄 Автообновление каждую секунду пока идёт захват
    if st.session_state.is_streaming:
        st_autorefresh(interval=1500, key="live_refresh")
        st.markdown('<span class="live-badge">🔴 LIVE</span>',
                     unsafe_allow_html=True)

    # Обработка новых потоков из очереди
    if st.session_state.is_streaming:
        new_flows = []
        try:
            while True:
                new_flows.append(st.session_state.flow_queue.get_nowait())
                if len(new_flows) >= 20: break
        except queue.Empty:
            pass

        if new_flows:
            batch = [[f['features'].get(c, 0) for c in models['features']]
                     for f in new_flows]
            X = np.nan_to_num(np.array(batch, dtype=np.float32),
                                nan=0.0, posinf=0.0, neginf=0.0)
            X_scaled = models['scaler'].transform(X)

            preds = predict_all(X_scaled, models,
                                 use_rf, use_xgb, use_ae, use_lstm)

            if preds:
                votes = np.array([p[1] for p in preds.values()])
                ensemble = (votes.mean(axis=0) > 0.5).astype(int)
            else:
                ensemble = np.zeros(len(new_flows), dtype=int)

            for i, f in enumerate(new_flows):
                entry = {'time': f['time'], 'src': f['src'], 'dst': f['dst'],
                         'proto': f['proto'], 'ensemble': int(ensemble[i])}
                for n, (_, p) in preds.items():
                    entry[n] = int(p[i])
                st.session_state.live_history.append(entry)

    # Отображение метрик и графиков
    if st.session_state.live_history:
        hist_df = pd.DataFrame(list(st.session_state.live_history))
        tf_count = len(hist_df)
        tp = (st.session_state.live_collector.packet_count
              if st.session_state.live_collector else 0)
        attacks = (hist_df['ensemble'] == 1).sum()
        rate = attacks / max(tf_count, 1) * 100
        active = (len(st.session_state.live_collector.flows)
                  if st.session_state.live_collector else 0)

        mc = st.columns(5)
        mc[0].metric("🔗 Потоков",  f"{tf_count:,}")
        mc[1].metric("📦 Пакетов",  f"{tp:,}")
        mc[2].metric("🚨 Атак",     f"{attacks:,}")
        mc[3].metric("📈 % атак",   f"{rate:.1f}%")
        mc[4].metric("⚡ Активных", f"{active}")

        if len(hist_df) >= 5:
            cc1, cc2 = st.columns(2)

            chart = hist_df.tail(50).copy()
            chart['idx'] = range(len(chart))
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=chart['idx'], y=chart['ensemble'],
                mode='lines+markers',
                line=dict(color='#E84855', width=2),
                marker=dict(size=8, color=['#E84855' if v else '#3BB273'
                                              for v in chart['ensemble']])))
            fig.update_layout(title="Поток (50)", height=300,
                               showlegend=False,
                               yaxis=dict(tickmode='array', tickvals=[0,1]))
            cc1.plotly_chart(fig, use_container_width=True)

            pie_data = pd.DataFrame({
                'Класс': ['Нормальные','Атаки'],
                'Кол-во': [(hist_df['ensemble']==0).sum(),
                            (hist_df['ensemble']==1).sum()]})
            fig_pie = px.pie(pie_data, values='Кол-во', names='Класс',
                              color='Класс',
                              color_discrete_map={'Нормальные':'#3BB273',
                                                   'Атаки':'#E84855'})
            fig_pie.update_layout(height=300)
            cc2.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("### 🚨 Последние потоки")
        display_cols = ['time','src','dst','proto','ensemble']
        for c in ['RF','XGB','AE','LSTM']:
            if c in hist_df.columns: display_cols.append(c)
        recent = hist_df[display_cols].tail(15).iloc[::-1]
        st.dataframe(
            recent.style.apply(
                lambda r: ['background-color: #ffe5e5']*len(r)
                          if r['ensemble']==1 else ['']*len(r), axis=1),
            use_container_width=True, hide_index=True)
    else:
        st.info("Нажми ▶️ Старт чтобы начать захват трафика")


# ============================================================
# 📊 СИМУЛЯЦИЯ — обновление через st_autorefresh
# ============================================================
elif mode == "📊 Симуляция":
    test_data = load_test_sample()
    if test_data is None:
        st.error("Тестовые данные не найдены"); st.stop()

    st.subheader("📊 Симуляция трафика")

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("▶️ Старт", disabled=st.session_state.sim_running,
                      use_container_width=True):
            st.session_state.sim_running = True
            st.rerun()
    with c2:
        if st.button("⏸ Стоп", disabled=not st.session_state.sim_running,
                      use_container_width=True):
            st.session_state.sim_running = False
            st.rerun()
    with c3:
        batch_size = st.slider("Записей за обновление", 1, 50, 10)

    # 🔄 Автообновление каждые 1.5 сек
    if st.session_state.sim_running:
        st_autorefresh(interval=1500, key="sim_refresh")
        st.markdown('<span class="live-badge">🔴 LIVE</span>',
                     unsafe_allow_html=True)

        # Обрабатываем batch_size записей за одно обновление
        for _ in range(batch_size):
            if st.session_state.current_idx >= len(test_data):
                st.session_state.current_idx = 0
            row = test_data.iloc[[st.session_state.current_idx]]
            X = row[models['features']].values.astype(np.float32)
            true_label = int(row['label'].values[0])

            preds = predict_all(X, models, use_rf, use_xgb, use_ae, use_lstm)
            predictions = {k: int(v[1][0]) for k, v in preds.items()}
            votes = list(predictions.values())
            ensemble = int(sum(votes) > len(votes) / 2) if votes else 0

            st.session_state.history.append({
                'time': datetime.now().strftime('%H:%M:%S'),
                'true': true_label, **predictions, 'ensemble': ensemble})
            st.session_state.current_idx += 1

    # Отображение
    if st.session_state.history:
        hist_df = pd.DataFrame(list(st.session_state.history))
        total = len(hist_df)
        attacks = (hist_df['ensemble'] == 1).sum()
        rate = attacks / max(total, 1) * 100
        fp = ((hist_df['ensemble']==1) & (hist_df['true']==0)).sum()
        tn = (hist_df['true']==0).sum()
        fpr = fp / max(tn, 1) * 100

        mc = st.columns(4)
        mc[0].metric("📦 Всего", f"{total:,}")
        mc[1].metric("🚨 Атак", f"{attacks:,}")
        mc[2].metric("📈 % атак", f"{rate:.1f}%")
        mc[3].metric("⚠️ FPR", f"{fpr:.1f}%")

        if len(hist_df) >= 5:
            cc1, cc2 = st.columns(2)

            chart = hist_df.tail(50).copy()
            chart['idx'] = range(len(chart))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=chart['idx'], y=chart['ensemble'],
                mode='lines+markers', line=dict(color='#E84855', width=2),
                marker=dict(size=8, color=['#E84855' if v else '#3BB273'
                                              for v in chart['ensemble']])))
            fig.update_layout(title="Поток", height=300, showlegend=False,
                               yaxis=dict(tickmode='array', tickvals=[0,1]))
            cc1.plotly_chart(fig, use_container_width=True)

            pie_data = pd.DataFrame({
                'Класс': ['Нормальные','Атаки'],
                'Кол-во': [(hist_df['ensemble']==0).sum(),
                            (hist_df['ensemble']==1).sum()]})
            fig_pie = px.pie(pie_data, values='Кол-во', names='Класс',
                              color='Класс',
                              color_discrete_map={'Нормальные':'#3BB273',
                                                   'Атаки':'#E84855'})
            fig_pie.update_layout(height=300)
            cc2.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("### 🚨 События")
        recent = hist_df.tail(10).iloc[::-1]
        st.dataframe(recent.style.apply(
            lambda r: ['background-color: #ffe5e5']*len(r)
                      if r['ensemble']==1 else ['']*len(r), axis=1),
            use_container_width=True, hide_index=True)
    else:
        st.info("Нажми ▶️ Старт чтобы начать симуляцию")


# ============================================================
# 📁 ЗАГРУЗКА (без while)
# ============================================================
elif mode == "📁 Загрузка файла":
    st.subheader("📁 Анализ CSV")
    st.info(f"💡 Файл должен содержать {len(models['features'])} признаков")

    uploaded = st.file_uploader("CSV", type=['csv'])
    if uploaded is not None:
        df_upload = pd.read_csv(uploaded)
        st.success(f"✅ {len(df_upload):,} строк")
        st.dataframe(df_upload.head(), use_container_width=True)

        if st.button("🚀 Анализировать", use_container_width=True):
            df_upload.columns = df_upload.columns.str.strip()
            available = [c for c in models['features']
                         if c in df_upload.columns]
            if len(available) < len(models['features']) * 0.5:
                st.error(f"Только {len(available)}/{len(models['features'])} признаков")
                st.stop()

            X_in = pd.DataFrame(0.0, index=df_upload.index,
                                 columns=models['features'])
            for c in available:
                X_in[c] = pd.to_numeric(df_upload[c], errors='coerce')
            X_in = X_in.replace([np.inf,-np.inf], np.nan).fillna(0)
            X_scaled = models['scaler'].transform(
                X_in.values.astype(np.float32))

            with st.spinner("Анализирую..."):
                preds = predict_all(X_scaled, models,
                                     use_rf, use_xgb, use_ae, use_lstm)

            st.markdown("### 📊 Результаты")
            sc = st.columns(len(preds))
            for col, (n, (_, p)) in zip(sc, preds.items()):
                col.metric(n, f"{p.sum():,}", f"{p.sum()/len(p)*100:.1f}%")

            ensemble = (np.array([p[1] for p in preds.values()]).mean(axis=0)
                        > 0.5).astype(int)
            st.markdown("### 🎯 Ансамбль")
            ec = st.columns(3)
            ec[0].metric("Записей",  f"{len(ensemble):,}")
            ec[1].metric("Аномалий", f"{ensemble.sum():,}")
            ec[2].metric("%", f"{ensemble.sum()/len(ensemble)*100:.1f}%")

            df_result = df_upload.copy()
            for n, (_, p) in preds.items():
                df_result[f'{n}_pred'] = p
            df_result['ensemble'] = ensemble

            attacks = df_result[df_result['ensemble']==1]
            if len(attacks) > 0:
                st.markdown("### 🚨 Аномалии")
                st.dataframe(attacks.head(100), use_container_width=True)
            csv = df_result.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Отчёт", csv, "report.csv", "text/csv")


# ============================================================
# 🔬 СРАВНЕНИЕ
# ============================================================
elif mode == "🔬 Сравнение моделей":
    st.subheader("🔬 Сравнение моделей")
    test_data = load_test_sample()
    if test_data is None: st.stop()

    n = st.slider("Записей", 100, min(10000, len(test_data)), 1000)
    if st.button("🚀 Запустить", use_container_width=True):
        sample = test_data.iloc[:n]
        X = sample[models['features']].values.astype(np.float32)
        y_true = sample['label'].values

        with st.spinner("Тестирую..."):
            from sklearn.metrics import f1_score, roc_auc_score
            preds = predict_all(X, models, use_rf, use_xgb, use_ae, use_lstm)

        results = {}
        name_map = {'RF':'Random Forest','XGB':'XGBoost',
                     'AE':'Autoencoder','LSTM':'LSTM'}
        for name, (score, pred) in preds.items():
            results[name_map[name]] = {
                'F1':  f1_score(y_true, pred),
                'AUC': roc_auc_score(y_true, score),
                'FPR': ((pred==1)&(y_true==0)).sum()/(y_true==0).sum()
            }

        df_res = pd.DataFrame(results).T.round(4)
        st.dataframe(df_res, use_container_width=True)

        cols = st.columns(3)
        for col, m, c in zip(cols, ['F1','AUC','FPR'],
                              ['#2E86AB','#3BB273','#E84855']):
            fig = px.bar(df_res, y=df_res.index, x=m, orientation='h',
                          color_discrete_sequence=[c])
            fig.update_layout(title=m, height=400, showlegend=False)
            col.plotly_chart(fig, use_container_width=True)


# ============================================================
# 📈 СТАТИСТИКА
# ============================================================
elif mode == "📈 Статистика":
    st.subheader("📈 Статистика")
    src = st.radio("Источник", ["Симуляция", "Live Capture"], horizontal=True)
    hist = (st.session_state.history if src == "Симуляция"
            else st.session_state.live_history)

    if len(hist) == 0:
        st.info("История пуста")
    else:
        hist_df = pd.DataFrame(list(hist))
        cols = st.columns(4)
        cols[0].metric("Событий", f"{len(hist_df):,}")
        cols[1].metric("Атак", f"{(hist_df['ensemble']==1).sum():,}")
        cols[2].metric("Норм.", f"{(hist_df['ensemble']==0).sum():,}")
        cols[3].metric("% атак", f"{(hist_df['ensemble']==1).mean()*100:.1f}%")

        if 'true' in hist_df.columns:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(hist_df['true'], hist_df['ensemble'])
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm, x=['Pred Normal','Pred Attack'],
                y=['True Normal','True Attack'],
                text=cm, texttemplate='%{text}', colorscale='Blues'))
            fig_cm.update_layout(title='Confusion Matrix', height=400)
            st.plotly_chart(fig_cm, use_container_width=True)

        ag = [c for c in ['RF','XGB','AE','LSTM'] if c in hist_df.columns]
        if len(ag) > 1:
            fig_corr = px.imshow(hist_df[ag].corr(),
                                  text_auto='.2f',
                                  color_continuous_scale='RdBu_r',
                                  zmin=-1, zmax=1,
                                  title='Корреляция моделей')
            st.plotly_chart(fig_corr, use_container_width=True)

        csv = hist_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Скачать", csv, f"{src}_hist.csv", "text/csv")


st.markdown("---")
st.markdown(
    "<center><sub>🛡️ IDS Monitor · Дипломная работа · "
    "Data Science PRO</sub></center>",
    unsafe_allow_html=True)
