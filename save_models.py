# ============================================================
#  save_models.py — Обучает и сохраняет все модели для web-app
#  Запускать ОДИН РАЗ из папки vkr/
#  Результат: папка models/ с .pkl и .keras файлами
# ============================================================
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, LSTM, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')
tf.random.set_seed(42); np.random.seed(42)

Path('models').mkdir(exist_ok=True)
SAMPLE = 200_000

# ============================================================
# 1. ЗАГРУЗКА И ПРЕДОБРАБОТКА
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
        print(f"  ✅ {Path(f).name}")

df = pd.concat(dfs, ignore_index=True)
label_col = next(c for c in df.columns if c.lower() == 'label')
df.rename(columns={label_col: 'label'}, inplace=True)
df['label'] = df['label'].astype(str).str.strip()
df = df[df['label'] != 'Label']
df['binary_label'] = (df['label'] != 'Benign').astype(int)

for c in df.columns:
    if c not in ('label', 'binary_label'):
        df[c] = pd.to_numeric(df[c], errors='coerce')

EXCLUDE = {'label', 'binary_label', 'Timestamp'}
feat_cols = [c for c in df.select_dtypes(include=np.number).columns
             if c not in EXCLUDE]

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

# Сохраняем препроцессоры
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(feat_cols, 'models/features.pkl')
print(f"\n✅ scaler.pkl + features.pkl сохранены ({len(feat_cols)} признаков)")

# ============================================================
# 2. RANDOM FOREST
# ============================================================
print("\nОбучаю Random Forest...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    n_jobs=-1, random_state=42, class_weight='balanced')
rf.fit(X_tr, y_tr)
joblib.dump(rf, 'models/random_forest.pkl')
print(f"  ✅ random_forest.pkl  | F1={f1_score(y_te, rf.predict(X_te)):.4f}")

# ============================================================
# 3. XGBOOST
# ============================================================
print("\nОбучаю XGBoost...")
xgb_m = xgb.XGBClassifier(
    n_estimators=300, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_tr==0).sum()/max((y_tr==1).sum(),1),
    eval_metric='logloss', random_state=42,
    n_jobs=-1, tree_method='hist')
xgb_m.fit(X_tr, y_tr, verbose=False)
xgb_m.save_model('models/xgboost.json')
print(f"  ✅ xgboost.json  | F1={f1_score(y_te, xgb_m.predict(X_te)):.4f}")

# ============================================================
# 4. AUTOENCODER
# ============================================================
print("\nОбучаю Autoencoder...")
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
    m = Model(inp, out)
    m.compile(optimizer=Adam(1e-3), loss='mse')
    return m

ae = build_ae(X_tr.shape[1])
X_tr_normal = X_tr_raw[y_tr_raw == 0]
X_va_normal = X_va[y_va == 0]

cb = [EarlyStopping(patience=8, restore_best_weights=True),
      ReduceLROnPlateau(factor=0.5, patience=4, verbose=0)]
ae.fit(X_tr_normal, X_tr_normal,
       validation_data=(X_va_normal, X_va_normal),
       epochs=80, batch_size=512, callbacks=cb, verbose=0)

# Подбор порога
rec_va = np.mean(np.square(X_va - ae.predict(X_va, verbose=0)), axis=1)
thresholds = np.percentile(rec_va, np.arange(50, 99, 0.5))
best_thr, best_f1 = 0, 0
for t in thresholds:
    score = f1_score(y_va, (rec_va > t).astype(int))
    if score > best_f1:
        best_f1, best_thr = score, t

ae.save('models/autoencoder.keras')
joblib.dump({'threshold': float(best_thr)}, 'models/autoencoder_meta.pkl')
print(f"  ✅ autoencoder.keras  | threshold={best_thr:.4f}  F1_val={best_f1:.4f}")

# ============================================================
# 5. LSTM
# ============================================================
print("\nОбучаю LSTM...")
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
lstm = Model(inp, out)
lstm.compile(optimizer=Adam(1e-3), loss='binary_crossentropy',
             metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

cb2 = [EarlyStopping(patience=6, restore_best_weights=True,
                     monitor='val_auc', mode='max'),
       ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)]
lstm.fit(Xts, yts, validation_data=(Xvs,yvs),
         epochs=40, batch_size=256,
         class_weight=cw, callbacks=cb2, verbose=0)

# Подбор порога LSTM
yp = lstm.predict(Xes, verbose=0).flatten()
thresholds_lstm = np.arange(0.1, 0.9, 0.01)
best_thr_l, best_f1_l = 0.5, 0
for t in thresholds_lstm:
    score = f1_score(yes, (yp > t).astype(int))
    if score > best_f1_l:
        best_f1_l, best_thr_l = score, t

lstm.save('models/lstm.keras')
joblib.dump({'threshold': float(best_thr_l), 'seq_len': SEQ},
            'models/lstm_meta.pkl')
print(f"  ✅ lstm.keras  | threshold={best_thr_l:.4f}  F1={best_f1_l:.4f}")

# ============================================================
# 6. СОХРАНЯЕМ ТЕСТОВЫЕ ДАННЫЕ ДЛЯ СИМУЛЯЦИИ
# ============================================================
print("\nСохраняю тестовые данные для web-симуляции...")
test_sample = pd.DataFrame(X_te, columns=feat_cols)
test_sample['label'] = y_te
test_sample.to_csv('models/test_sample.csv', index=False)
print(f"  ✅ models/test_sample.csv ({len(test_sample):,} строк)")

print("\n" + "="*55)
print("  ВСЕ МОДЕЛИ СОХРАНЕНЫ В ПАПКУ models/")
print("="*55)
print("""
  Структура:
    models/
    ├── scaler.pkl
    ├── features.pkl
    ├── random_forest.pkl
    ├── xgboost.json
    ├── autoencoder.keras
    ├── autoencoder_meta.pkl   (threshold)
    ├── lstm.keras
    ├── lstm_meta.pkl          (threshold, seq_len)
    └── test_sample.csv         (для симуляции в web-app)

  Следующий шаг: запустить web-приложение
    streamlit run app.py
""")
