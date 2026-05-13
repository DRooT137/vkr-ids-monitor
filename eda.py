# ============================================================
#  EDA — CICIDS 2018 + UNSW-NB15
#  Запускать из папки VKR/
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ─── Папки ───────────────────────────────────────────────────
Path('plots').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   '#F8F9FA',
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
})
PALETTE = ['#2E86AB', '#E84855', '#3BB273', '#F4A261', '#8338EC',
           '#06D6A0', '#FFB703', '#FB8500', '#C77DFF']


# ============================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ============================================================

# ─── CICIDS 2018 ─────────────────────────────────────────────
print("Загружаю CICIDS 2018...")
cicids_files = [
    'data/cicids2018/friday_02_03.csv',
    'data/cicids2018/friday_16_02.csv',
]
dfs_cicids = []
for f in cicids_files:
    if Path(f).exists():
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()
        dfs_cicids.append(df)
        print(f"  ✅ {Path(f).name}  →  {df.shape}")
    else:
        print(f"  ❌ Не найден: {f}")

df_cicids = pd.concat(dfs_cicids, ignore_index=True)
# Унифицируем имя столбца метки
if 'Label' in df_cicids.columns:
    df_cicids.rename(columns={'Label': 'label'}, inplace=True)
df_cicids['label'] = df_cicids['label'].str.strip()
print(f"\nCICIDS итого: {df_cicids.shape}")

# ─── UNSW-NB15 ───────────────────────────────────────────────
print("\nЗагружаю UNSW-NB15...")
unsw_combined = Path('data/unsw_nb15/unsw_combined.csv')

if unsw_combined.exists():
    df_unsw = pd.read_csv(unsw_combined, low_memory=False)
    print(f"  ✅ unsw_combined.csv  →  {df_unsw.shape}")
else:
    # Собираем из 4 файлов если combined не создан
    UNSW_COLUMNS = [
        'srcip','sport','dstip','dsport','proto','state','dur','sbytes',
        'dbytes','sttl','dttl','sloss','dloss','service','Sload','Dload',
        'Spkts','Dpkts','swin','dwin','stcpb','dtcpb','smeansz','dmeansz',
        'trans_depth','res_bdy_len','Sjit','Djit','Stime','Ltime','Sintpkt',
        'Dintpkt','tcprtt','synack','ackdat','is_sm_ips_ports','ct_state_ttl',
        'ct_flw_http_mthd','is_ftp_login','ct_ftp_cmd','ct_srv_src','ct_srv_dst',
        'ct_dst_ltm','ct_src_ltm','ct_src_dport_ltm','ct_dst_sport_ltm',
        'ct_dst_src_ltm','attack_cat','label'
    ]
    dfs_unsw = []
    for i in range(1, 5):
        f = f'data/unsw_nb15/UNSW-NB15_{i}.csv'
        if Path(f).exists():
            df = pd.read_csv(f, header=None, names=UNSW_COLUMNS, low_memory=False)
            dfs_unsw.append(df)
    df_unsw = pd.concat(dfs_unsw, ignore_index=True)

# Чистим пробелы в attack_cat
df_unsw['attack_cat'] = df_unsw['attack_cat'].astype(str).str.strip()
df_unsw['attack_cat'] = df_unsw['attack_cat'].replace('nan', 'Normal')
print(f"\nUNSW-NB15 итого: {df_unsw.shape}")


# ============================================================
# 2. РАСПРЕДЕЛЕНИЕ КЛАССОВ
# ============================================================
print("\n[1/6] Строю распределение классов...")

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# CICIDS
counts_c = df_cicids['label'].value_counts()
colors_c = [PALETTE[0] if v == 'Benign' else PALETTE[1] for v in counts_c.index]
bars = axes[0].barh(counts_c.index, counts_c.values, color=colors_c, height=0.6)
axes[0].set_title('CICIDS 2018 — Классы трафика')
axes[0].set_xlabel('Количество записей')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
for bar, val in zip(bars, counts_c.values):
    axes[0].text(bar.get_width() + counts_c.max()*0.01,
                 bar.get_y() + bar.get_height()/2,
                 f'{val:,}', va='center', fontsize=9)

# UNSW — по типам атак
counts_u = df_unsw['attack_cat'].value_counts().head(10)
colors_u = [PALETTE[0] if v == 'Normal' else PALETTE[1] for v in counts_u.index]
bars2 = axes[1].barh(counts_u.index, counts_u.values, color=colors_u, height=0.6)
axes[1].set_title('UNSW-NB15 — Типы атак (топ-10)')
axes[1].set_xlabel('Количество записей')
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
for bar, val in zip(bars2, counts_u.values):
    axes[1].text(bar.get_width() + counts_u.max()*0.01,
                 bar.get_y() + bar.get_height()/2,
                 f'{val:,}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('plots/01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ plots/01_class_distribution.png")


# ============================================================
# 3. ДИСБАЛАНС КЛАССОВ — КРУГОВЫЕ ДИАГРАММЫ
# ============================================================
print("[2/6] Анализирую дисбаланс...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# CICIDS бинарный дисбаланс
cicids_binary = df_cicids['label'].apply(
    lambda x: 'Benign' if x == 'Benign' else 'Attack')
cicids_counts = cicids_binary.value_counts()
axes[0].pie(cicids_counts.values,
            labels=cicids_counts.index,
            colors=[PALETTE[0], PALETTE[1]],
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('CICIDS 2018 — Benign vs Attack')

# UNSW бинарный дисбаланс
unsw_counts = df_unsw['label'].value_counts()
unsw_counts.index = ['Normal' if i == 0 else 'Attack' for i in unsw_counts.index]
axes[1].pie(unsw_counts.values,
            labels=unsw_counts.index,
            colors=[PALETTE[0], PALETTE[1]],
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title('UNSW-NB15 — Normal vs Attack')

plt.suptitle('Дисбаланс классов', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/02_class_imbalance.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ plots/02_class_imbalance.png")


# ============================================================
# 4. ЧИСЛОВЫЕ ПРИЗНАКИ — КОРРЕЛЯЦИОННАЯ МАТРИЦА
# ============================================================
print("[3/6] Строю корреляционную матрицу...")

# Числовые признаки CICIDS (исключаем метки и IP)
drop_cols = {'label', 'Flow ID', 'Source IP', 'Destination IP',
             'Source Port', 'Destination Port', 'Timestamp',
             'SimillarHTTP', 'Inbound'}
num_cols_c = [c for c in df_cicids.select_dtypes(include=np.number).columns
              if c not in drop_cols]

df_sample = (df_cicids[num_cols_c]
             .replace([np.inf, -np.inf], np.nan)
             .dropna()
             .sample(n=min(30_000, len(df_cicids)), random_state=42))

# Топ-15 признаков по дисперсии
top15 = df_sample.std().nlargest(15).index.tolist()
corr = df_sample[top15].corr()

fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', vmin=-1, vmax=1, center=0,
            linewidths=0.4, annot_kws={'size': 8}, ax=ax)
ax.set_title('Корреляционная матрица — топ-15 признаков (CICIDS 2018)',
             fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('plots/03_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ plots/03_correlation_matrix.png")


# ============================================================
# 5. BOX PLOTS — РАЗДЕЛИМОСТЬ КЛАССОВ
# ============================================================
print("[4/6] Строю box plots...")

# Топ-6 признаков с наибольшей разницей медиан между классами
df_cicids['binary'] = (df_cicids['label'] != 'Benign').astype(int)
diff_medians = {}
for col in num_cols_c[:30]:
    try:
        m0 = df_cicids[df_cicids['binary']==0][col].replace(
            [np.inf,-np.inf], np.nan).dropna().median()
        m1 = df_cicids[df_cicids['binary']==1][col].replace(
            [np.inf,-np.inf], np.nan).dropna().median()
        diff_medians[col] = abs(m1 - m0)
    except:
        pass

top6_diff = sorted(diff_medians, key=diff_medians.get, reverse=True)[:6]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for ax, feat in zip(axes.flatten(), top6_diff):
    data_b = df_cicids[df_cicids['binary']==0][feat].replace(
        [np.inf,-np.inf], np.nan).dropna().sample(
        n=min(5000, len(df_cicids[df_cicids['binary']==0])), random_state=42)
    data_a = df_cicids[df_cicids['binary']==1][feat].replace(
        [np.inf,-np.inf], np.nan).dropna().sample(
        n=min(5000, len(df_cicids[df_cicids['binary']==1])), random_state=42)
    ax.boxplot([data_b, data_a],
               labels=['Benign', 'Attack'],
               patch_artist=True,
               boxprops=dict(facecolor='#2E86AB', alpha=0.6),
               medianprops=dict(color='#E84855', linewidth=2.5))
    ax.set_title(feat, fontsize=10)
    ax.set_ylabel('Значение')

plt.suptitle('Разделимость классов по ключевым признакам (CICIDS 2018)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/04_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()
print("  ✅ plots/04_boxplots.png")


# ============================================================
# 6. СРАВНЕНИЕ ДАТАСЕТОВ
# ============================================================
print("[5/6] Сравниваю датасеты...")

# Числовые признаки UNSW
drop_unsw = {'label', 'attack_cat', 'srcip', 'dstip', 'sport',
             'dsport', 'Stime', 'Ltime'}
num_cols_u = [c for c in df_unsw.select_dtypes(include=np.number).columns
              if c not in drop_unsw]

summary = pd.DataFrame({
    'Датасет':       ['CICIDS 2018',        'UNSW-NB15'],
    'Строк':         [f"{len(df_cicids):,}", f"{len(df_unsw):,}"],
    'Признаков':     [len(num_cols_c),       len(num_cols_u)],
    'Классов атак':  [df_cicids['label'].nunique() - 1,
                      df_unsw['attack_cat'].nunique() - 1],
    'Нормальных %':  [
        f"{(df_cicids['label']=='Benign').mean()*100:.1f}%",
        f"{(df_unsw['label']==0).mean()*100:.1f}%"
    ],
    'Атак %': [
        f"{(df_cicids['label']!='Benign').mean()*100:.1f}%",
        f"{(df_unsw['label']==1).mean()*100:.1f}%"
    ],
})
print("\n" + summary.to_string(index=False))
summary.to_csv('results/dataset_summary.csv', index=False)


# ============================================================
# 7. ПРОПУСКИ И INF-ЗНАЧЕНИЯ
# ============================================================
print("\n[6/6] Проверяю качество данных...")

for df, name, cols in [(df_cicids, 'CICIDS 2018', num_cols_c),
                        (df_unsw,   'UNSW-NB15',   num_cols_u)]:
    sub = df[cols].replace([np.inf, -np.inf], np.nan)
    missing = sub.isnull().sum()
    problem = missing[missing > 0]
    if problem.empty:
        print(f"  ✅ {name}: пропусков нет")
    else:
        print(f"  ⚠️  {name}: проблемные столбцы:")
        print(problem.to_string())


# ============================================================
# ИТОГОВЫЙ ОТЧЁТ
# ============================================================
print("\n" + "="*55)
print("  EDA ЗАВЕРШЁН УСПЕШНО")
print("="*55)
print(f"\nCICIDS 2018:")
print(f"  Строк         : {len(df_cicids):,}")
print(f"  Числ. признаков: {len(num_cols_c)}")
print(f"  Классы        : {df_cicids['label'].value_counts().to_dict()}")
print(f"\nUNSW-NB15:")
print(f"  Строк         : {len(df_unsw):,}")
print(f"  Числ. признаков: {len(num_cols_u)}")
print(f"  Атак (label=1): {(df_unsw['label']==1).sum():,}")
print(f"\nГрафики сохранены в папку: plots/")
print(f"Сводка сохранена в       : results/dataset_summary.csv")
print(f"\nСледующий шаг: запусти models_architecture.py")
