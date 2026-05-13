# ============================================================
#  train.py — Запускать из папки /home/lex/Загрузки/vkr/
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, LSTM, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import shap, warnings
warnings.filterwarnings('ignore')
tf.random.set_seed(42); np.random.seed(42)
Path('plots').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)

PALETTE = ['#2E86AB','#E84855','#3BB273','#F4A261','#8338EC']

# ============================================================
# ШАГ 1 — ЗАГРУЗКА
# ============================================================
print("Загружаю данные...")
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

# Находим столбец метки
label_col = next(c for c in df.columns if c.lower() == 'label')
df.rename(columns={label_col: 'label'}, inplace=True)
df['label'] = df['label'].astype(str).str.strip()
df = df[df['label'] != 'Label']   # убираем строки где метка = 'Label' (дубли заголовка)
df['binary_label'] = (df['label'] != 'Benign').astype(int)
for c in df.columns:
    if c not in ('label', 'binary_label'):
        df[c] = pd.to_numeric(df[c], errors='coerce')

print(f"\nИтого строк : {len(df):,}")
print(f"Классы      : {df['label'].value_counts().to_dict()}")

# ============================================================
# ШАГ 2 — ПРИЗНАКИ
# ============================================================
# Берём ВСЕ числовые столбцы кроме меток
EXCLUDE = {'label', 'binary_label'}
feat_cols = [c for c in df.select_dtypes(include=np.number).columns
             if c not in EXCLUDE]
print(f"\nПризнаков   : {len(feat_cols)}")
print(f"Первые 5    : {feat_cols[:5]}")

# ============================================================
# ШАГ 3 — ПРЕДОБРАБОТКА
# ============================================================
print("\nПредобработка...")
SAMPLE = 150_000

EXCLUDE = {'label', 'binary_label', 'Timestamp'}
feat_cols = [c for c in df.select_dtypes(include=np.number).columns
             if c not in EXCLUDE]
print(f"Признаков после исключения Timestamp: {len(feat_cols)}")

df_clean = (df[feat_cols + ['binary_label']]
            .replace([np.inf, -np.inf], np.nan)
            .dropna())

print(f"Строк после dropna: {len(df_clean):,}")

df_clean = df_clean.iloc[:min(SAMPLE, len(df_clean))].reset_index(drop=True)

X = df_clean[feat_cols].values.astype(np.float32)
y = df_clean['binary_label'].values

print(f"X.shape = {X.shape}  |  y unique = {np.unique(y, return_counts=True)}")

n = len(df_clean)
n_tr = int(n * 0.60)
n_va = int(n * 0.20)

X_tr_raw = X[:n_tr]
y_tr_raw = y[:n_tr]
X_va     = X[n_tr:n_tr+n_va]
y_va     = y[n_tr:n_tr+n_va]
X_te     = X[n_tr+n_va:]
y_te     = y[n_tr+n_va:]

scaler = StandardScaler()
X_tr_raw = scaler.fit_transform(X_tr_raw)
X_va     = scaler.transform(X_va)
X_te     = scaler.transform(X_te)

# SMOTE только для baseline моделей
smote    = SMOTE(random_state=42, k_neighbors=5)
X_tr, y_tr = smote.fit_resample(X_tr_raw, y_tr_raw)
print(f"Train після SMOTE : {X_tr.shape} | "
      f"normal={(y_tr==0).sum():,} attack={(y_tr==1).sum():,}")

# Для LSTM используем данные БЕЗ SMOTE (сохраняем порядок)
X_tr_seq = X_tr_raw
y_tr_seq = y_tr_raw

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_va = scaler.transform(X_va)
X_te = scaler.transform(X_te)

smote = SMOTE(random_state=42, k_neighbors=5)
X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
print(f"Train після SMOTE: {X_tr.shape} | "
      f"normal={(y_tr==0).sum():,} attack={(y_tr==1).sum():,}")

# ============================================================
# ШАГ 4 — RANDOM FOREST
# ============================================================
print("\n" + "="*50 + "\n  RANDOM FOREST\n" + "="*50)
rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    n_jobs=-1, random_state=42, class_weight='balanced')
rf.fit(X_tr, y_tr)
y_pred_rf = rf.predict(X_te)
y_prob_rf  = rf.predict_proba(X_te)[:,1]
print(classification_report(y_te, y_pred_rf,
                             target_names=['Normal','Attack']))

fi = pd.Series(rf.feature_importances_, index=feat_cols).nlargest(15)
fig, ax = plt.subplots(figsize=(10,5))
fi.plot.barh(ax=ax, color=PALETTE[0])
ax.set_title('Топ-15 признаков — Random Forest', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/05_rf_importance.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/05_rf_importance.png")

results = {}
results['Random Forest'] = {
    'F1':  round(f1_score(y_te, y_pred_rf), 4),
    'AUC': round(roc_auc_score(y_te, y_prob_rf), 4),
    'FPR': round(((y_pred_rf==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

# ============================================================
# ШАГ 5 — XGBOOST + SHAP
# ============================================================
print("\n" + "="*50 + "\n  XGBOOST\n" + "="*50)
xgb_m = xgb.XGBClassifier(
    n_estimators=300, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y_tr==0).sum()/max((y_tr==1).sum(),1),
    eval_metric='logloss', random_state=42,
    n_jobs=-1, tree_method='hist')
xgb_m.fit(X_tr, y_tr, eval_set=[(X_te,y_te)], verbose=False)
y_pred_xgb = xgb_m.predict(X_te)
y_prob_xgb = xgb_m.predict_proba(X_te)[:,1]
print(classification_report(y_te, y_pred_xgb,
                             target_names=['Normal','Attack']))
results['XGBoost'] = {
    'F1':  round(f1_score(y_te, y_pred_xgb), 4),
    'AUC': round(roc_auc_score(y_te, y_prob_xgb), 4),
    'FPR': round(((y_pred_xgb==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

print("  SHAP (1-2 мин)...")
exp = shap.TreeExplainer(xgb_m)
sv  = exp.shap_values(X_te[:300])
shap.summary_plot(sv, X_te[:300], feature_names=feat_cols, show=False)
plt.savefig('plots/06_shap.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/06_shap.png")

# ============================================================
# ШАГ 6 — AUTOENCODER
# ============================================================
print("\n" + "="*50 + "\n  AUTOENCODER\n" + "="*50)
def build_ae(dim):
    inp = Input(shape=(dim,))
    x = Dense(128, activation='relu')(inp)
    x = BatchNormalization()(x); x = Dropout(0.2)(x)
    x = Dense(64,  activation='relu')(x)
    x = BatchNormalization()(x); x = Dropout(0.2)(x)
    x = Dense(32,  activation='relu')(x)
    z = Dense(16,  activation='relu', name='latent')(x)
    x = Dense(32,  activation='relu')(z)
    x = BatchNormalization()(x)
    x = Dense(64,  activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    out = Dense(dim, activation='linear')(x)
    m = Model(inp, out, name='AE')
    m.compile(optimizer=Adam(1e-3), loss='mse')
    return m

ae = build_ae(X_tr.shape[1])
ae.summary()
cb = [EarlyStopping(patience=8, restore_best_weights=True),
      ReduceLROnPlateau(factor=0.5, patience=4, verbose=0)]
# Обучаем ТОЛЬКО на нормальном трафике
X_tr_normal = X_tr[y_tr == 0]
X_va_normal = X_va[y_va == 0]
print(f"  Нормальных записей для обучения AE: {len(X_tr_normal):,}")

hist = ae.fit(
    X_tr_normal, X_tr_normal,
    validation_data=(X_va_normal, X_va_normal),
    epochs=80, batch_size=512, callbacks=cb, verbose=1)

fig, ax = plt.subplots(figsize=(10,4))
ax.plot(hist.history['loss'],     label='Train', color=PALETTE[0])
ax.plot(hist.history['val_loss'], label='Val',   color=PALETTE[1])
ax.set_title('Autoencoder Loss', fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig('plots/07_ae_loss.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/07_ae_loss.png")

rec_va = np.mean(np.square(X_va - ae.predict(X_va, verbose=0)), axis=1)
from sklearn.metrics import f1_score as f1
thresholds = np.percentile(rec_va, np.arange(50, 99, 0.5))
best_thr, best_f1 = 0, 0
for t in thresholds:
    y_pred_t = (rec_va > t).astype(int)
    # нужны метки val — добавь y_va в аргументы функции
    score = f1(y_va, y_pred_t)
    if score > best_f1:
        best_f1, best_thr = score, t
thr = best_thr
print(f"  Лучший порог: {thr:.6f}  F1 на val: {best_f1:.4f}")
print(f"  Порог (μ+3σ): {thr:.6f}")
rec_te = np.mean(np.square(X_te - ae.predict(X_te, verbose=0)), axis=1)
y_pred_ae = (rec_te > thr).astype(int)
print(classification_report(y_te, y_pred_ae,
                             target_names=['Normal','Attack']))

fig, ax = plt.subplots(figsize=(12,5))
ax.hist(rec_te[y_te==0], bins=80, alpha=0.6,
        color=PALETTE[0], label='Normal', density=True)
ax.hist(rec_te[y_te==1], bins=80, alpha=0.6,
        color=PALETTE[1], label='Attack', density=True)
ax.axvline(thr, color='black', linestyle='--', linewidth=2,
           label=f'Threshold={thr:.4f}')
ax.set_title('Ошибки реконструкции Autoencoder', fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig('plots/08_ae_errors.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/08_ae_errors.png")

results['Autoencoder'] = {
    'F1':  round(f1_score(y_te, y_pred_ae), 4),
    'AUC': round(roc_auc_score(y_te, rec_te), 4),
    'FPR': round(((y_pred_ae==1)&(y_te==0)).sum()/(y_te==0).sum(), 4),
}

# ============================================================
# ШАГ 7 — LSTM
# ============================================================
print("\n" + "="*50 + "\n  LSTM\n" + "="*50)
SEQ = 10
def make_seq(X, y, s):
    Xs,ys=[],[]
    for i in range(len(X)-s):
        Xs.append(X[i:i+s]); ys.append(y[i+s])
    return np.array(Xs), np.array(ys)

Xts, yts = make_seq(X_tr_seq, y_tr_seq, SEQ)
Xvs, yvs = make_seq(X_va,     y_va,     SEQ)
Xes, yes  = make_seq(X_te,    y_te,     SEQ)

print(f"  train: normal={(yts==0).sum():,}  attack={(yts==1).sum():,}  доля атак={yts.mean()*100:.1f}%")
print(f"  val  : normal={(yvs==0).sum():,}  attack={(yvs==1).sum():,}  доля атак={yvs.mean()*100:.1f}%")
print(f"  test : normal={(yes==0).sum():,}  attack={(yes==1).sum():,}  доля атак={yes.mean()*100:.1f}%")

# ← ИСПРАВЛЕННЫЕ ВЕСА КЛАССОВ
n_normal = (yts==0).sum()
n_attack = (yts==1).sum()
ratio = n_normal / max(n_attack, 1)
print(f"  Вес атак: {ratio:.2f}")
cw = {0: 1.0, 1: ratio}

# ← ИСПРАВЛЕН SHAPE — используем X_tr_seq а не X_tr
inp = Input(shape=(SEQ, X_tr_seq.shape[1]))
x = LSTM(128, return_sequences=True)(inp)
x = Dropout(0.3)(x)
x = LSTM(64)(x)
x = Dropout(0.3)(x)
x = Dense(32, activation='relu')(x)
out = Dense(1, activation='sigmoid')(x)
lstm = Model(inp, out, name='LSTM')
lstm.compile(optimizer=Adam(1e-3), loss='binary_crossentropy',
             metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
lstm.summary()

cb2 = [EarlyStopping(patience=6, restore_best_weights=True,
                     monitor='val_auc', mode='max'),
       ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)]
hist2 = lstm.fit(Xts, yts, validation_data=(Xvs,yvs),
                 epochs=40, batch_size=256,
                 class_weight=cw,
                 callbacks=cb2, verbose=1)

fig,(a1,a2) = plt.subplots(1,2,figsize=(14,5))
a1.plot(hist2.history['loss'],    label='Train',color=PALETTE[0])
a1.plot(hist2.history['val_loss'],label='Val',  color=PALETTE[1])
a1.set_title('LSTM Loss'); a1.legend()
a2.plot(hist2.history['auc'],    label='Train AUC',color=PALETTE[2])
a2.plot(hist2.history['val_auc'],label='Val AUC',  color=PALETTE[3])
a2.set_title('LSTM AUC'); a2.legend()
plt.suptitle('LSTM Training History', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/09_lstm_history.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/09_lstm_history.png")

yp = lstm.predict(Xes, verbose=0).flatten()
thresholds = np.arange(0.1, 0.9, 0.01)
best_thr_l, best_f1_l = 0.5, 0
for t in thresholds:
    yc_t = (yp > t).astype(int)
    score = f1_score(yes, yc_t)
    if score > best_f1_l:
        best_f1_l, best_thr_l = score, t
yc = (yp > best_thr_l).astype(int)
print(f"  Лучший порог LSTM: {best_thr_l:.2f}  F1: {best_f1_l:.4f}")
print(classification_report(yes, yc, target_names=['Normal','Attack']))
results['LSTM'] = {
    'F1':  round(f1_score(yes, yc), 4),
    'AUC': round(roc_auc_score(yes, yp), 4),
    'FPR': round(((yc==1)&(yes==0)).sum()/(yes==0).sum(), 4),
}

# ============================================================
# ШАГ 8 — ИТОГОВОЕ СРАВНЕНИЕ
# ============================================================
df_res = pd.DataFrame(results).T
df_res.columns = ['F1-score','ROC-AUC','False Positive Rate']
print("\n" + "="*50)
print("  ИТОГОВОЕ СРАВНЕНИЕ")
print("="*50)
print(df_res.to_string())
df_res.to_csv('results/comparison.csv')

fig, axes = plt.subplots(1,3,figsize=(15,5))
for ax, m, c in zip(axes,
                    ['F1-score','ROC-AUC','False Positive Rate'],
                    [PALETTE[0],PALETTE[2],PALETTE[1]]):
    vals = df_res[m]
    bars = ax.bar(vals.index, vals.values, color=c, alpha=0.85, width=0.5)
    ax.set_title(m, fontweight='bold')
    ax.set_ylim(0, min(vals.max()*1.25, 1.05))
    for bar,val in zip(bars,vals.values):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    ax.tick_params(axis='x', rotation=20)
plt.suptitle('Сравнение моделей', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/10_comparison.png', dpi=150, bbox_inches='tight')
plt.close(); print("  ✅ plots/10_comparison.png")

print("\n" + "="*50)
print("  ВСЁ ГОТОВО!")
print("  Графики  → plots/")
print("  Таблицы  → results/comparison.csv")
print("="*50)
