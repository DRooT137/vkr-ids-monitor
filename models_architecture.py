# ============================================================
#  МОДЕЛИ — Обнаружение аномалий в сетевом трафике
#  Запускать из папки VKR/
#  Датасеты: CICIDS 2018 + UNSW-NB15
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score,
                              f1_score, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (Dense, LSTM, RepeatVector,
                                      TimeDistributed, Dropout,
                                      BatchNormalization)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import shap
import warnings
warnings.filterwarnings('ignore')

tf.random.set_seed(42)
np.random.seed(42)

Path('plots').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)

PALETTE = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#8338EC']


# ============================================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ============================================================

def load_cicids() -> pd.DataFrame:
    files = [
        'data/cicids2018/friday_02_03.csv',
        'data/cicids2018/friday_16_02.csv',
    ]
    dfs = []
    for f in files:
        if Path(f).exists():
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    # Переименовываем метку в нижний регистр
    for col in df.columns:
        if col.strip().lower() == 'label':
            df.rename(columns={col: 'label'}, inplace=True)
            break
    df['label'] = df['label'].astype(str).str.strip()
    df['binary_label'] = (df['label'] != 'Benign').astype(int)
    return df


def load_unsw() -> pd.DataFrame:
    f = 'data/unsw_nb15/unsw_combined.csv'
    df = pd.read_csv(f, low_memory=False)
    df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
    df['binary_label'] = df['label'].astype(int)
    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    # Просто берём ВСЕ числовые столбцы кроме меток
    drop = {'label', 'binary_label', 'attack_cat'}
    return [c for c in df.select_dtypes(include=np.number).columns
            if c.lower() not in {d.lower() for d in drop}]


def preprocess(df: pd.DataFrame, sample_size: int = 150_000):
    feat_cols = get_feature_cols(df)
    print(f"  [DEBUG] feat_cols: {len(feat_cols)}")
    print(f"  [DEBUG] df.columns: {list(df.columns)[:10]}")          # ← добавь
    print(f"  [DEBUG] df.dtypes:\n{df.dtypes.value_counts()}")       # ← добавь
    print(f"  [DEBUG] числовых в df: {len(df.select_dtypes(include='number').columns)}")  # ← добавь
    df_clean = (df[feat_cols + ['binary_label']]
                .replace([np.inf, -np.inf], np.nan)
                .dropna())
    df_clean = df_clean.sample(
        n=min(sample_size, len(df_clean)), random_state=42)

    X = df_clean[feat_cols].values
    y = df_clean['binary_label'].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=0.25, random_state=42, stratify=y_tr)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    X_te = scaler.transform(X_te)

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_tr_bal, y_tr_bal = smote.fit_resample(X_tr, y_tr)

    print(f"  Train после SMOTE : {X_tr_bal.shape} "
          f"| normal={(y_tr_bal==0).sum():,} "
          f"attack={(y_tr_bal==1).sum():,}")
    print(f"  Val  : {X_va.shape}")
    print(f"  Test : {X_te.shape}")

    return X_tr_bal, X_va, X_te, y_tr_bal, y_va, y_te, scaler, feat_cols


# ============================================================
# 2. BASELINE — Random Forest + XGBoost
# ============================================================

def train_baseline(X_tr, X_te, y_tr, y_te, feat_names, prefix='cicids'):
    print(f"\n{'='*50}\n  BASELINE ({prefix})\n{'='*50}")
    results = {}

    # Random Forest
    print("\nОбучаю Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_leaf=5,
        n_jobs=-1, random_state=42, class_weight='balanced')
    rf.fit(X_tr, y_tr)
    y_pred_rf = rf.predict(X_te)
    y_prob_rf  = rf.predict_proba(X_te)[:, 1]
    print(classification_report(y_te, y_pred_rf,
                                 target_names=['Normal', 'Attack']))
    fpr_rf = ((y_pred_rf==1) & (y_te==0)).sum() / (y_te==0).sum()
    results['Random Forest'] = {
        'F1':  round(f1_score(y_te, y_pred_rf), 4),
        'AUC': round(roc_auc_score(y_te, y_prob_rf), 4),
        'FPR': round(fpr_rf, 4),
    }

    fi = pd.Series(rf.feature_importances_,
                   index=feat_names).nlargest(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    fi.plot.barh(ax=ax, color=PALETTE[0])
    ax.set_title(f'Топ-15 признаков — Random Forest ({prefix})',
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'plots/05_rf_importance_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/05_rf_importance_{prefix}.png")

    # XGBoost
    print("\nОбучаю XGBoost...")
    scale_pos = (y_tr==0).sum() / max((y_tr==1).sum(), 1)
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric='logloss', random_state=42,
        n_jobs=-1, tree_method='hist')
    xgb_model.fit(X_tr, y_tr,
                  eval_set=[(X_te, y_te)], verbose=False)
    y_pred_xgb = xgb_model.predict(X_te)
    y_prob_xgb = xgb_model.predict_proba(X_te)[:, 1]
    print(classification_report(y_te, y_pred_xgb,
                                 target_names=['Normal', 'Attack']))
    fpr_xgb = ((y_pred_xgb==1) & (y_te==0)).sum() / (y_te==0).sum()
    results['XGBoost'] = {
        'F1':  round(f1_score(y_te, y_pred_xgb), 4),
        'AUC': round(roc_auc_score(y_te, y_prob_xgb), 4),
        'FPR': round(fpr_xgb, 4),
    }

    print("  Считаю SHAP (1-2 мин)...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_vals  = explainer.shap_values(X_te[:300])
    shap.summary_plot(shap_vals, X_te[:300],
                      feature_names=feat_names, show=False)
    plt.savefig(f'plots/06_shap_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/06_shap_{prefix}.png")

    return results, rf, xgb_model


# ============================================================
# 3. AUTOENCODER
# ============================================================

def build_autoencoder(input_dim: int) -> Model:
    inp = Input(shape=(input_dim,))
    x = Dense(128, activation='relu')(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    latent = Dense(16, activation='relu', name='latent')(x)
    x = Dense(32, activation='relu')(latent)
    x = BatchNormalization()(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    out = Dense(input_dim, activation='linear')(x)
    model = Model(inp, out, name='Autoencoder')
    model.compile(optimizer=Adam(1e-3), loss='mse')
    return model


def train_autoencoder(X_tr, X_va, X_te, y_te, prefix='cicids'):
    print(f"\n{'='*50}\n  AUTOENCODER ({prefix})\n{'='*50}")
    ae = build_autoencoder(X_tr.shape[1])
    ae.summary()

    cb = [EarlyStopping(patience=8, restore_best_weights=True,
                        monitor='val_loss'),
          ReduceLROnPlateau(factor=0.5, patience=4, verbose=0)]

    history = ae.fit(
        X_tr, X_tr,
        validation_data=(X_va, X_va),
        epochs=80, batch_size=512,
        callbacks=cb, verbose=1)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history['loss'],     label='Train', color=PALETTE[0])
    ax.plot(history.history['val_loss'], label='Val',   color=PALETTE[1])
    ax.set_title(f'Autoencoder Loss ({prefix})', fontweight='bold')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE'); ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/07_ae_loss_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/07_ae_loss_{prefix}.png")

    rec_va    = np.mean(np.square(X_va - ae.predict(X_va, verbose=0)), axis=1)
    threshold = rec_va.mean() + 3 * rec_va.std()
    print(f"  Порог (μ+3σ): {threshold:.6f}")

    rec_te    = np.mean(np.square(X_te - ae.predict(X_te, verbose=0)), axis=1)
    y_pred_ae = (rec_te > threshold).astype(int)
    print(classification_report(y_te, y_pred_ae,
                                 target_names=['Normal', 'Attack']))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.hist(rec_te[y_te==0], bins=80, alpha=0.6,
            color=PALETTE[0], label='Normal', density=True)
    ax.hist(rec_te[y_te==1], bins=80, alpha=0.6,
            color=PALETTE[1], label='Attack', density=True)
    ax.axvline(threshold, color='black', linestyle='--',
               linewidth=2, label=f'Threshold={threshold:.4f}')
    ax.set_title(f'Ошибки реконструкции ({prefix})', fontweight='bold')
    ax.set_xlabel('MSE'); ax.legend()
    plt.tight_layout()
    plt.savefig(f'plots/08_ae_errors_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/08_ae_errors_{prefix}.png")

    fpr_ae = ((y_pred_ae==1) & (y_te==0)).sum() / (y_te==0).sum()
    return ae, {
        'F1':  round(f1_score(y_te, y_pred_ae), 4),
        'AUC': round(roc_auc_score(y_te, rec_te), 4),
        'FPR': round(fpr_ae, 4),
    }, threshold


# ============================================================
# 4. LSTM
# ============================================================

def make_sequences(X, y, seq_len=10):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i: i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)


def build_lstm(seq_len, n_feat):
    inp = Input(shape=(seq_len, n_feat))
    x = LSTM(128, return_sequences=True)(inp)
    x = Dropout(0.3)(x)
    x = LSTM(64)(x)
    x = Dropout(0.3)(x)
    x = Dense(32, activation='relu')(x)
    out = Dense(1, activation='sigmoid')(x)
    model = Model(inp, out, name='LSTM')
    model.compile(optimizer=Adam(1e-3),
                  loss='binary_crossentropy',
                  metrics=['accuracy',
                           tf.keras.metrics.AUC(name='auc')])
    return model


def train_lstm(X_tr, X_va, X_te, y_tr, y_va, y_te,
               seq_len=10, prefix='cicids'):
    print(f"\n{'='*50}\n  LSTM ({prefix})\n{'='*50}")

    X_tr_s, y_tr_s = make_sequences(X_tr, y_tr, seq_len)
    X_va_s, y_va_s = make_sequences(X_va, y_va, seq_len)
    X_te_s, y_te_s = make_sequences(X_te, y_te, seq_len)

    cw_arr = compute_class_weight('balanced',
                                   classes=np.unique(y_tr_s), y=y_tr_s)
    cw = {0: cw_arr[0], 1: cw_arr[1]}

    lstm = build_lstm(seq_len, X_tr.shape[1])
    lstm.summary()

    cb = [EarlyStopping(patience=6, restore_best_weights=True,
                        monitor='val_auc', mode='max'),
          ReduceLROnPlateau(factor=0.5, patience=3, verbose=0)]

    history = lstm.fit(
        X_tr_s, y_tr_s,
        validation_data=(X_va_s, y_va_s),
        epochs=40, batch_size=256,
        class_weight=cw,
        callbacks=cb, verbose=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history['loss'],     label='Train', color=PALETTE[0])
    ax1.plot(history.history['val_loss'], label='Val',   color=PALETTE[1])
    ax1.set_title('LSTM Loss'); ax1.legend()
    ax2.plot(history.history['auc'],     label='Train AUC', color=PALETTE[2])
    ax2.plot(history.history['val_auc'], label='Val AUC',   color=PALETTE[3])
    ax2.set_title('LSTM AUC'); ax2.legend()
    plt.suptitle(f'LSTM Training ({prefix})', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'plots/09_lstm_history_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/09_lstm_history_{prefix}.png")

    y_prob = lstm.predict(X_te_s, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    print(classification_report(y_te_s, y_pred,
                                 target_names=['Normal', 'Attack']))
    fpr_l = ((y_pred==1) & (y_te_s==0)).sum() / (y_te_s==0).sum()
    return lstm, {
        'F1':  round(f1_score(y_te_s, y_pred), 4),
        'AUC': round(roc_auc_score(y_te_s, y_prob), 4),
        'FPR': round(fpr_l, 4),
    }


# ============================================================
# 5. ИТОГОВОЕ СРАВНЕНИЕ
# ============================================================

def compare_and_save(all_results: dict, prefix: str):
    df_res = pd.DataFrame(all_results).T
    df_res.columns = ['F1-score', 'ROC-AUC', 'False Positive Rate']
    print(f"\n{'='*50}\n  СРАВНЕНИЕ — {prefix.upper()}\n{'='*50}")
    print(df_res.to_string())
    df_res.to_csv(f'results/comparison_{prefix}.csv')

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, color in zip(
            axes,
            ['F1-score', 'ROC-AUC', 'False Positive Rate'],
            [PALETTE[0], PALETTE[2], PALETTE[1]]):
        vals = df_res[metric]
        bars = ax.bar(vals.index, vals.values,
                      color=color, alpha=0.85, width=0.5)
        ax.set_title(metric, fontweight='bold')
        ax.set_ylim(0, min(vals.max() * 1.25, 1.05))
        for bar, val in zip(bars, vals.values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)
        ax.tick_params(axis='x', rotation=20)
    plt.suptitle(f'Сравнение моделей — {prefix.upper()}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'plots/10_comparison_{prefix}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ plots/10_comparison_{prefix}.png")
    print(f"  ✅ results/comparison_{prefix}.csv")


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':

    # 'cicids' | 'unsw' | 'both'
    DATASET = 'cicids'

    datasets = []
    if DATASET in ('cicids', 'both'):
        print("\nЗагружаю CICIDS 2018...")
        datasets.append((load_cicids(), 'cicids'))
    if DATASET in ('unsw', 'both'):
        print("\nЗагружаю UNSW-NB15...")
        datasets.append((load_unsw(), 'unsw'))

    for df, prefix in datasets:
        print(f"\n{'#'*55}\n  ДАТАСЕТ: {prefix.upper()}\n{'#'*55}")

        print("\nПредобработка...")
        (X_tr, X_va, X_te,
         y_tr, y_va, y_te,
         scaler, feat_names) = preprocess(df, sample_size=150_000)

        all_results = {}

        baseline, rf_m, xgb_m = train_baseline(
            X_tr, X_te, y_tr, y_te, feat_names, prefix)
        all_results.update(baseline)

        ae_m, ae_res, thr = train_autoencoder(
            X_tr, X_va, X_te, y_te, prefix)
        all_results['Autoencoder'] = ae_res

        lstm_m, lstm_res = train_lstm(
            X_tr, X_va, X_te, y_tr, y_va, y_te,
            seq_len=10, prefix=prefix)
        all_results['LSTM'] = lstm_res

        compare_and_save(all_results, prefix)

    print("\n" + "="*55)
    print("  ВСЁ ГОТОВО!")
    print("  Графики  → plots/")
    print("  Таблицы  → results/")
    print("  Следующий шаг → Глава 3 диплома")
    print("="*55)
