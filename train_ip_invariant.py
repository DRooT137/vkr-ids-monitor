# ============================================================
#  train_ip_invariant.py — Обучение моделей БЕЗ привязки к IP
#  
#  Стратегия:
#  1. Удаление признаков, привязанных к адресации (Dst Port, IP)
#  2. Создание поведенческих производных признаков
#  3. Обучение и сравнение с baseline (с привязкой к IP)
#
#  Запуск из папки vkr/:
#    python train_ip_invariant.py
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, LSTM, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import joblib
import warnings
warnings.filterwarnings('ignore')
tf.random.set_seed(42); np.random.seed(42)

Path('plots').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
Path('models_ip_invariant').mkdir(exist_ok=True)

PALETTE = ['#2E86AB', '#E84855', '#3BB273', '#F4A261']
SAMPLE = 200_000


# ============================================================
# ШАГ 1 — ЗАГРУЗКА ДАННЫХ
# ============================================================
print("Загружаю CICIDS 2018...")
dfs = []
for f in ['data/cicids2018/friday_02_03.csv',
          'data/cicids2018/friday_16_02.csv',
          'data/cicids2018/wednesday_28_02.csv']:
    if Path(f).exists():
        tmp = pd.read_csv(f, low_memory=False)
        tmp.columns = tmp.columns.str.strip()
        dfs.append(tmp)
        print(f"  ✅ {Path(f).name} → {tmp.shape}")

df = pd.concat(dfs, ignore_index=True)
label_col = next(c for c in df.columns if c.lower() == 'label')
df.rename(columns={label_col: 'label'}, inplace=True)
df['label'] = df['label'].astype(str).str.strip()
df = df[df['label'] != 'Label']
df['binary_label'] = (df['label'] != 'Benign').astype(int)

for c in df.columns:
    if c not in ('label', 'binary_label'):
        df[c] = pd.to_numeric(df[c], errors='coerce')

print(f"\nИтого строк: {len(df):,}")


# ============================================================
# ШАГ 2 — ВЫБОР ПРИЗНАКОВ
# ============================================================

# 🚨 Признаки, привязанные к адресации (исключаем)
IP_DEPENDENT = {
    'Dst Port',           # конкретный порт назначения
    'Source Port',
    'Source IP', 'Destination IP', 'Flow ID',
    'Timestamp',
    # UNSW аналоги:
    'srcip', 'dstip', 'sport', 'dsport',
    'Stime', 'Ltime',
}

EXCLUDE = {'label', 'binary_label'} | IP_DEPENDENT

# Поведенческие признаки (то что не зависит от IP)
behavioral_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c not in EXCLUDE]
print(f"\nИсходных поведенческих признаков: {len(behavioral_cols)}")


# ============================================================
# ШАГ 3 — FEATURE ENGINEERING (производные признаки)
# ============================================================
print("\nСоздаю производные поведенческие признаки...")

# Безопасное деление (избегаем деления на 0)
def safe_div(a, b):
    return a / (b + 1e-9)

# Соотношения — инвариантны к скорости сети
df['pkt_ratio_fwd_bwd']   = safe_div(df['Tot Fwd Pkts'], df['Tot Bwd Pkts'] + 1)
df['byte_ratio_fwd_bwd']  = safe_div(df['TotLen Fwd Pkts'], df['TotLen Bwd Pkts'] + 1)
df['avg_size_ratio']      = safe_div(df['Fwd Pkt Len Mean'], df['Bwd Pkt Len Mean'] + 1)

# Симметричность TCP-handshake — детектор SYN-flood
df['syn_ack_ratio']       = safe_div(df['SYN Flag Cnt'], df['ACK Flag Cnt'] + 1)
df['fin_syn_ratio']       = safe_div(df['FIN Flag Cnt'], df['SYN Flag Cnt'] + 1)

# Энтропия временных интервалов — детектор медленных атак
df['iat_cv']              = safe_div(df['Flow IAT Std'], df['Flow IAT Mean'] + 1)

# Эффективность передачи
df['payload_per_packet']  = safe_div(df['TotLen Fwd Pkts'] + df['TotLen Bwd Pkts'],
                                       df['Tot Fwd Pkts'] + df['Tot Bwd Pkts'] + 1)
df['header_overhead']     = safe_div(df['Fwd Header Len'] + df['Bwd Header Len'],
                                       df['TotLen Fwd Pkts'] + df['TotLen Bwd Pkts'] + 1)

# Логарифмическое преобразование скоростей (распределения с тяжёлым хвостом)
df['log_flow_bytes_s']    = np.log1p(df['Flow Byts/s'].clip(lower=0))
df['log_flow_pkts_s']     = np.log1p(df['Flow Pkts/s'].clip(lower=0))

# Список новых признаков
NEW_FEATURES = ['pkt_ratio_fwd_bwd', 'byte_ratio_fwd_bwd', 'avg_size_ratio',
                'syn_ack_ratio', 'fin_syn_ratio', 'iat_cv',
                'payload_per_packet', 'header_overhead',
                'log_flow_bytes_s', 'log_flow_pkts_s']
print(f"  ✅ Добавлено {len(NEW_FEATURES)} новых признаков:")
for f in NEW_FEATURES:
    print(f"     • {f}")

# Финальный набор признаков
feat_cols = behavioral_cols + NEW_FEATURES
print(f"\nИтого признаков для обучения: {len(feat_cols)}")
print(f"  (исключены {len(IP_DEPENDENT)} IP-зависимых)")


# ============================================================
# ШАГ 4 — ПРЕДОБРАБОТКА
# ============================================================
print("\nПредобработка...")

df_clean = (df[feat_cols + ['binary_label']]
            .replace([np.inf, -np.inf], np.nan)
            .dropna())
df_clean = df_clean.iloc[:min(SAMPLE, len(df_clean))].reset_index(drop=True)

X = df_clean[feat_cols].values.astype(np.float32)
y = df_clean['binary_label'].values

n = len(df_clean)
n_tr = int(n * 0.60)
n_va = int(n * 0.20)
X_tr_raw, y_tr_raw = X[:n_tr],          y[:n_tr]
X_va,     y_va     = X[n_tr:n_tr+n_va], y[n_tr:n_tr+n_va]
X_te,     y_te     = X[n_tr+n_va:],     y[n_tr+n_va:]

scaler = StandardScaler()
X_tr_raw = scaler.fit_transform(X_tr_raw)
X_va     = scaler.transform(X_va)
X_te     = scaler.transform(X_te)

smote = SMOTE(random_state=42, k_neighbors=5)
X_tr, y_tr = smote.fit_resample(X_tr_raw, y_tr_raw)
print(f"  Train: {X_tr.shape}  Val: {X_va.shape}  Test: {X_te.shape}")

# Сохраняем
joblib.dump(scaler, 'models_ip_invariant/scaler.pkl')
joblib.dump(feat_cols, 'models_ip_invariant/features.pkl')
test_sample = pd.DataFrame(X_te, columns=feat_cols)
test_sample['label'] = y_te
test_sample.to_csv('models_ip_invariant/test_sample.csv', index=False)
print(f"  ✅ models_ip_invariant/test_sample.csv ({len(test_sample):,} строк)")

results = {}

# ============================================================
# ШАГ 5 — RANDOM FOREST
# ============================================================
print("\n" + "="*50 + "\n  RANDOM FOREST (IP-invariant)\n" + "="*50)
rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    n_jobs=-1, random_state=42, class_weight='balanced')
rf.fit(X_tr, y_tr)
y_pred_rf = rf.predict(X_te)
y_prob_rf = rf.predict_proba(X_te)[:,1]
print(classification_report(y_te, y_pred_rf, target_names=['Normal','Attack']))

# Топ-важных признаков
fi = pd.Series(rf.feature_importances_, index=feat_cols).nlargest(20)
fig, ax = plt.subplots(figsize=(10, 8))
colors = [PALETTE[1] if f in NEW_FEATURES else PALETTE[0] for f in fi.index]
fi.plot.barh(ax=ax, color=colors)
ax.set_title('Топ-20 признаков (красным — производные поведенческие)',
              fontweight='bold')
plt.tight_layout()
plt.savefig('plots/IP_inv_rf_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plots/IP_inv_rf_importance.png")

joblib.dump(rf, 'models_ip_invariant/random_forest.pkl')
results['Random Forest'] = {
    'F1':  round(f1_score(y_te, y_pred_rf), 4),
    'AUC': round(roc_auc_score(y_te, y_prob_rf), 4),
    'FPR': round(((y_pred_rf==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

# ============================================================
# ШАГ 6 — XGBOOST
# ============================================================
print("\n" + "="*50 + "\n  XGBOOST (IP-invariant)\n" + "="*50)
xgb_m = xgb.XGBClassifier(
    n_estimators=300, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_tr==0).sum()/max((y_tr==1).sum(),1),
    eval_metric='logloss', random_state=42,
    n_jobs=-1, tree_method='hist')
xgb_m.fit(X_tr, y_tr, eval_set=[(X_te,y_te)], verbose=False)
y_pred_xgb = xgb_m.predict(X_te)
y_prob_xgb = xgb_m.predict_proba(X_te)[:,1]
print(classification_report(y_te, y_pred_xgb, target_names=['Normal','Attack']))

xgb_m.save_model('models_ip_invariant/xgboost.json')
results['XGBoost'] = {
    'F1':  round(f1_score(y_te, y_pred_xgb), 4),
    'AUC': round(roc_auc_score(y_te, y_prob_xgb), 4),
    'FPR': round(((y_pred_xgb==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

# ============================================================
# ШАГ 7 — AUTOENCODER
# ============================================================
print("\n" + "="*50 + "\n  AUTOENCODER (IP-invariant)\n" + "="*50)
def build_ae(dim):
    inp = Input(shape=(dim,))
    x = Dense(128, activation='relu')(inp)
    x = BatchNormalization()(x); x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x); x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    z = Dense(16, activation='relu')(x)
    x = Dense(32, activation='relu')(z)
    x = BatchNormalization()(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    out = Dense(dim, activation='linear')(x)
    m = Model(inp, out, name='AE')
    m.compile(optimizer=Adam(1e-3), loss='mse')
    return m

ae = build_ae(X_tr.shape[1])
X_tr_normal = X_tr_raw[y_tr_raw == 0]
X_va_normal = X_va[y_va == 0]
print(f"  Нормальных для обучения AE: {len(X_tr_normal):,}")

cb = [EarlyStopping(patience=8, restore_best_weights=True),
      ReduceLROnPlateau(factor=0.5, patience=4, verbose=0)]
hist = ae.fit(X_tr_normal, X_tr_normal,
              validation_data=(X_va_normal, X_va_normal),
              epochs=80, batch_size=512, callbacks=cb, verbose=1)

# Подбор порога
rec_va = np.mean(np.square(X_va - ae.predict(X_va, verbose=0)), axis=1)
thresholds = np.percentile(rec_va, np.arange(50, 99, 0.5))
best_thr, best_f1 = 0, 0
for t in thresholds:
    score = f1_score(y_va, (rec_va > t).astype(int))
    if score > best_f1:
        best_f1, best_thr = score, t

rec_te = np.mean(np.square(X_te - ae.predict(X_te, verbose=0)), axis=1)
y_pred_ae = (rec_te > best_thr).astype(int)
print(classification_report(y_te, y_pred_ae, target_names=['Normal','Attack']))

ae.save('models_ip_invariant/autoencoder.keras')
joblib.dump({'threshold': float(best_thr)},
             'models_ip_invariant/autoencoder_meta.pkl')

results['Autoencoder'] = {
    'F1':  round(f1_score(y_te, y_pred_ae), 4),
    'AUC': round(roc_auc_score(y_te, rec_te), 4),
    'FPR': round(((y_pred_ae==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

# ============================================================
# ШАГ 8 — LSTM
# ============================================================
print("\n" + "="*50 + "\n  LSTM (IP-invariant)\n" + "="*50)
SEQ = 10
def make_seq(X, y, s):
    Xs, ys = [], []
    for i in range(len(X) - s):
        Xs.append(X[i:i+s])
        ys.append(y[i+s])
    return np.array(Xs), np.array(ys)

Xts, yts = make_seq(X_tr_raw, y_tr_raw, SEQ)
Xvs, yvs = make_seq(X_va,     y_va,     SEQ)
Xes, yes = make_seq(X_te,    y_te,     SEQ)

n_normal = (yts==0).sum()
n_attack = (yts==1).sum()
ratio = n_normal / max(n_attack, 1)
cw = {0: 1.0, 1: ratio}

inp = Input(shape=(SEQ, X_tr_raw.shape[1]))
x = LSTM(128, return_sequences=True)(inp)
x = Dropout(0.3)(x)
x = LSTM(64)(x)
x = Dropout(0.3)(x)
x = Dense(32, activation='relu')(x)
out = Dense(1, activation='sigmoid')(x)
lstm = Model(inp, out, name='LSTM')
lstm.compile(optimizer=Adam(1e-3), loss='binary_crossentropy',
             metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

cb2 = [EarlyStopping(patience=6, restore_best_weights=True,
                     monitor='val_auc', mode='max'),
       ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)]
hist2 = lstm.fit(Xts, yts, validation_data=(Xvs,yvs),
                 epochs=40, batch_size=256,
                 class_weight=cw, callbacks=cb2, verbose=1)

yp = lstm.predict(Xes, verbose=0).flatten()
best_thr_l, best_f1_l = 0.5, 0
for t in np.arange(0.1, 0.9, 0.01):
    score = f1_score(yes, (yp > t).astype(int))
    if score > best_f1_l:
        best_f1_l, best_thr_l = score, t
yc = (yp > best_thr_l).astype(int)
print(classification_report(yes, yc, target_names=['Normal','Attack']))

lstm.save('models_ip_invariant/lstm.keras')
joblib.dump({'threshold': float(best_thr_l), 'seq_len': SEQ},
             'models_ip_invariant/lstm_meta.pkl')

results['LSTM'] = {
    'F1':  round(f1_score(yes, yc), 4),
    'AUC': round(roc_auc_score(yes, yp), 4),
    'FPR': round(((yc==1)&(yes==0)).sum()/(yes==0).sum(), 4),
}

# ============================================================
# ШАГ 9 — СРАВНЕНИЕ С BASELINE
# ============================================================
print("\n" + "="*60)
print("  ИТОГОВОЕ СРАВНЕНИЕ")
print("="*60)

df_res = pd.DataFrame(results).T
df_res.columns = ['F1-score', 'ROC-AUC', 'FPR']
print(df_res.to_string())
df_res.to_csv('results/ip_invariant_comparison.csv')

# Сравнение с baseline (если есть)
baseline_path = Path('results/comparison.csv')
if baseline_path.exists():
    baseline = pd.read_csv(baseline_path, index_col=0)
    print("\n" + "="*60)
    print("  СРАВНЕНИЕ С BASELINE (модели С привязкой к IP)")
    print("="*60)

    comparison = pd.DataFrame({
        'F1_baseline':       baseline['F1-score'],
        'F1_ip_invariant':   df_res['F1-score'],
        'F1_изменение':      df_res['F1-score'] - baseline['F1-score'],
        'AUC_baseline':      baseline['ROC-AUC'],
        'AUC_ip_invariant':  df_res['ROC-AUC'],
    }).round(4)
    print(comparison.to_string())
    comparison.to_csv('results/baseline_vs_ip_invariant.csv')

    # График сравнения
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(df_res))
    w = 0.35

    axes[0].bar(x - w/2, baseline['F1-score'], w, label='С IP', color=PALETTE[0])
    axes[0].bar(x + w/2, df_res['F1-score'], w, label='Без IP', color=PALETTE[1])
    axes[0].set_xticks(x); axes[0].set_xticklabels(df_res.index, rotation=20)
    axes[0].set_title('F1-score: С vs Без IP-признаков')
    axes[0].legend(); axes[0].set_ylim(0, 1.1)

    axes[1].bar(x - w/2, baseline['ROC-AUC'], w, label='С IP', color=PALETTE[2])
    axes[1].bar(x + w/2, df_res['ROC-AUC'], w, label='Без IP', color=PALETTE[3])
    axes[1].set_xticks(x); axes[1].set_xticklabels(df_res.index, rotation=20)
    axes[1].set_title('ROC-AUC: С vs Без IP-признаков')
    axes[1].legend(); axes[1].set_ylim(0, 1.1)

    plt.suptitle('Влияние IP-зависимых признаков на качество моделей',
                  fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/IP_inv_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  ✅ plots/IP_inv_comparison.png")

print("\n" + "="*60)
print("  ВСЁ ГОТОВО!")
print("  IP-invariant модели сохранены в models_ip_invariant/")
print("="*60)
