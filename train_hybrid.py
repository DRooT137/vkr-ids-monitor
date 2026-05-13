# ============================================================
#  train_hybrid.py — LSTM-Autoencoder (Гибридная модель)
#  Запускать ПОСЛЕ train.py и train_unsw.py
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (LSTM, RepeatVector, TimeDistributed,
                                      Dense, Dropout)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')
tf.random.set_seed(42); np.random.seed(42)
Path('plots').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)

PALETTE = ['#2E86AB','#E84855','#3BB273','#F4A261','#8338EC']
SEQ = 10
SAMPLE = 150_000


def make_seq(X, y, s):
    Xs, ys = [], []
    for i in range(len(X) - s):
        Xs.append(X[i: i+s])
        ys.append(y[i+s])
    return np.array(Xs), np.array(ys)


def build_lstm_autoencoder(seq_len, n_features):
    inp = Input(shape=(seq_len, n_features), name='input')
    x = LSTM(128, return_sequences=False, name='encoder_lstm')(inp)
    x = Dropout(0.2)(x)
    latent = Dense(32, activation='relu', name='bottleneck')(x)
    x = RepeatVector(seq_len, name='repeat')(latent)
    x = LSTM(128, return_sequences=True, name='decoder_lstm')(x)
    x = Dropout(0.2)(x)
    out = TimeDistributed(Dense(n_features), name='output')(x)
    model = Model(inp, out, name='LSTM_Autoencoder')
    model.compile(optimizer=Adam(1e-3), loss='mse')
    return model


def train_hybrid(X_tr_seq, y_tr_seq, X_va, y_va, X_te, y_te,
                 dataset_name: str):
    print(f"\n{'='*55}")
    print(f"  LSTM-AUTOENCODER ({dataset_name})")
    print(f"{'='*55}")

    Xts, yts = make_seq(X_tr_seq, y_tr_seq, SEQ)
    Xvs, yvs = make_seq(X_va,     y_va,     SEQ)
    Xes, yes = make_seq(X_te,    y_te,     SEQ)

    print(f"  train seq: {Xts.shape}  доля атак={yts.mean()*100:.1f}%")
    print(f"  val   seq: {Xvs.shape}  доля атак={yvs.mean()*100:.1f}%")
    print(f"  test  seq: {Xes.shape}  доля атак={yes.mean()*100:.1f}%")

    Xts_normal = Xts[yts == 0]
    Xvs_normal = Xvs[yvs == 0]
    print(f"  Нормальных train seq: {len(Xts_normal):,}")

    model = build_lstm_autoencoder(SEQ, X_tr_seq.shape[1])
    model.summary()

    cb = [EarlyStopping(patience=6, restore_best_weights=True,
                        monitor='val_loss'),
          ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)]

    hist = model.fit(
        Xts_normal, Xts_normal,
        validation_data=(Xvs_normal, Xvs_normal),
        epochs=40, batch_size=128,
        callbacks=cb, verbose=1)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist.history['loss'],     label='Train', color=PALETTE[0])
    ax.plot(hist.history['val_loss'], label='Val',   color=PALETTE[1])
    ax.set_title(f'LSTM-Autoencoder Loss ({dataset_name})',
                 fontweight='bold')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE'); ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/11_hybrid_loss_{dataset_name}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/11_hybrid_loss_{dataset_name}.png")

    print("  Считаю ошибки реконструкции...")
    pred_va = model.predict(Xvs, verbose=0)
    rec_va  = np.mean(np.square(Xvs - pred_va), axis=(1, 2))
    pred_te = model.predict(Xes, verbose=0)
    rec_te  = np.mean(np.square(Xes - pred_te), axis=(1, 2))

    # ────────────────────────────────────────────────────────
    # ИСПРАВЛЕНИЕ: автоматическое определение направления
    # ────────────────────────────────────────────────────────
    auc_direct = roc_auc_score(yvs, rec_va)
    print(f"\n  AUC на val (rec → attack): {auc_direct:.4f}")

    if auc_direct < 0.5:
        print(f"  ⚠️  AUC < 0.5 → ИНВЕРТИРУЕМ направление")
        print(f"     (атака = НИЗКАЯ ошибка реконструкции,")
        print(f"      модель восстанавливает однообразные атаки лучше")
        print(f"      чем разнообразный нормальный трафик)")
        rec_va_use = -rec_va
        rec_te_use = -rec_te
        inverted = True
    else:
        print(f"  ✅ Стандартное направление: атака = высокая ошибка")
        rec_va_use = rec_va
        rec_te_use = rec_te
        inverted = False

    thresholds = np.percentile(rec_va_use, np.arange(50, 99, 0.5))
    best_thr, best_f1 = 0, 0
    for t in thresholds:
        yp_t = (rec_va_use > t).astype(int)
        score = f1_score(yvs, yp_t)
        if score > best_f1:
            best_f1, best_thr = score, t
    print(f"  Лучший порог: {best_thr:.6f}  F1 на val: {best_f1:.4f}")

    y_pred = (rec_te_use > best_thr).astype(int)
    print("\n" + classification_report(yes, y_pred,
                                        target_names=['Normal', 'Attack']))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.hist(rec_te[yes==0], bins=80, alpha=0.6,
            color=PALETTE[0], label='Normal', density=True)
    ax.hist(rec_te[yes==1], bins=80, alpha=0.6,
            color=PALETTE[1], label='Attack', density=True)
    thr_display = -best_thr if inverted else best_thr
    ax.axvline(thr_display, color='black', linestyle='--', linewidth=2,
               label=f'Threshold={thr_display:.4f}')
    title_suffix = ' [инвертировано]' if inverted else ''
    ax.set_title(f'Ошибки реконструкции LSTM-Autoencoder '
                 f'({dataset_name}){title_suffix}',
                 fontweight='bold')
    ax.set_xlabel('MSE'); ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/12_hybrid_errors_{dataset_name}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/12_hybrid_errors_{dataset_name}.png")

    fpr = ((y_pred==1) & (yes==0)).sum() / (yes==0).sum()
    return {
        'F1':       round(f1_score(yes, y_pred), 4),
        'AUC':      round(roc_auc_score(yes, rec_te_use), 4),
        'FPR':      round(fpr, 4),
        'Inverted': 'Yes' if inverted else 'No',
    }


# ============================================================
# ШАГ 1 — CICIDS 2018
# ============================================================
print("\n" + "#"*55)
print("  ЗАГРУЗКА CICIDS 2018")
print("#"*55)

dfs = []
for f in ['data/cicids2018/friday_02_03.csv',
          'data/cicids2018/friday_16_02.csv',
          'data/cicids2018/wednesday_28_02.csv']:
    if Path(f).exists():
        tmp = pd.read_csv(f, low_memory=False)
        tmp.columns = tmp.columns.str.strip()
        dfs.append(tmp)
        print(f"  ✅ {Path(f).name} → {tmp.shape}")

df_c = pd.concat(dfs, ignore_index=True)
label_col = next(c for c in df_c.columns if c.lower() == 'label')
df_c.rename(columns={label_col: 'label'}, inplace=True)
df_c['label'] = df_c['label'].astype(str).str.strip()
df_c = df_c[df_c['label'] != 'Label']
df_c['binary_label'] = (df_c['label'] != 'Benign').astype(int)

for c in df_c.columns:
    if c not in ('label', 'binary_label'):
        df_c[c] = pd.to_numeric(df_c[c], errors='coerce')

EXCLUDE_C = {'label', 'binary_label', 'Timestamp'}
feat_c = [c for c in df_c.select_dtypes(include=np.number).columns
          if c not in EXCLUDE_C]

df_c_clean = (df_c[feat_c + ['binary_label']]
              .replace([np.inf, -np.inf], np.nan)
              .dropna())
df_c_clean = df_c_clean.iloc[:min(SAMPLE, len(df_c_clean))].reset_index(drop=True)

X_c = df_c_clean[feat_c].values.astype(np.float32)
y_c = df_c_clean['binary_label'].values

n = len(df_c_clean)
n_tr, n_va = int(n*0.60), int(n*0.20)
X_c_tr, y_c_tr = X_c[:n_tr],          y_c[:n_tr]
X_c_va, y_c_va = X_c[n_tr:n_tr+n_va], y_c[n_tr:n_tr+n_va]
X_c_te, y_c_te = X_c[n_tr+n_va:],     y_c[n_tr+n_va:]

scaler_c = StandardScaler()
X_c_tr = scaler_c.fit_transform(X_c_tr)
X_c_va = scaler_c.transform(X_c_va)
X_c_te = scaler_c.transform(X_c_te)

print(f"\n  CICIDS: train={X_c_tr.shape}  val={X_c_va.shape}  test={X_c_te.shape}")

result_cicids = train_hybrid(X_c_tr, y_c_tr,
                              X_c_va, y_c_va,
                              X_c_te, y_c_te,
                              'cicids')


# ============================================================
# ШАГ 2 — UNSW-NB15
# ============================================================
print("\n" + "#"*55)
print("  ЗАГРУЗКА UNSW-NB15")
print("#"*55)

df_u = pd.read_csv('data/unsw_nb15/unsw_combined.csv', low_memory=False)
df_u['attack_cat'] = df_u['attack_cat'].astype(str).str.strip()
df_u['binary_label'] = df_u['label'].astype(int)
print(f"  ✅ Строк: {len(df_u):,}")

EXCLUDE_U = {'label', 'binary_label', 'attack_cat',
             'srcip', 'dstip', 'sport', 'dsport',
             'proto', 'state', 'service',
             'Stime', 'Ltime'}
feat_u = [c for c in df_u.select_dtypes(include=np.number).columns
          if c not in EXCLUDE_U]

df_u_clean = (df_u[feat_u + ['binary_label']]
              .replace([np.inf, -np.inf], np.nan)
              .dropna())
df_u_clean = df_u_clean.iloc[:min(SAMPLE, len(df_u_clean))].reset_index(drop=True)

X_u = df_u_clean[feat_u].values.astype(np.float32)
y_u = df_u_clean['binary_label'].values

n = len(df_u_clean)
n_tr, n_va = int(n*0.60), int(n*0.20)
X_u_tr, y_u_tr = X_u[:n_tr],          y_u[:n_tr]
X_u_va, y_u_va = X_u[n_tr:n_tr+n_va], y_u[n_tr:n_tr+n_va]
X_u_te, y_u_te = X_u[n_tr+n_va:],     y_u[n_tr+n_va:]

scaler_u = StandardScaler()
X_u_tr = scaler_u.fit_transform(X_u_tr)
X_u_va = scaler_u.transform(X_u_va)
X_u_te = scaler_u.transform(X_u_te)

print(f"\n  UNSW: train={X_u_tr.shape}  val={X_u_va.shape}  test={X_u_te.shape}")

result_unsw = train_hybrid(X_u_tr, y_u_tr,
                            X_u_va, y_u_va,
                            X_u_te, y_u_te,
                            'unsw')


# ============================================================
# ШАГ 3 — ИТОГОВОЕ СРАВНЕНИЕ
# ============================================================
print("\n" + "="*55)
print("  LSTM-AUTOENCODER — ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("="*55)

df_final = pd.DataFrame({
    'CICIDS 2018': result_cicids,
    'UNSW-NB15':   result_unsw,
}).T
df_final.columns = ['F1-score', 'ROC-AUC', 'False Positive Rate', 'Inverted']
print(df_final.to_string())
df_final.to_csv('results/hybrid_comparison.csv')

df_plot = df_final[['F1-score', 'ROC-AUC', 'False Positive Rate']].astype(float)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, metric, color in zip(
        axes,
        ['F1-score', 'ROC-AUC', 'False Positive Rate'],
        [PALETTE[0], PALETTE[2], PALETTE[1]]):
    vals = df_plot[metric]
    bars = ax.bar(vals.index, vals.values,
                  color=color, alpha=0.85, width=0.5)
    ax.set_title(metric, fontweight='bold')
    ax.set_ylim(0, min(vals.max()*1.25, 1.05))
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
plt.suptitle('LSTM-Autoencoder — Сравнение по датасетам',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/13_hybrid_comparison.png',
            dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  ✅ plots/13_hybrid_comparison.png")
print(f"  ✅ results/hybrid_comparison.csv")

print("\n" + "="*55)
print("  ГИБРИДНАЯ МОДЕЛЬ ГОТОВА!")
print("="*55)
