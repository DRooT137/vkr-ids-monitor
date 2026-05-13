import pandas as pd
import numpy as np
from pathlib import Path

# ─── Пути к файлам ───────────────────────────────────────────
BASE = Path('data')   # или просто Path('data') если запускаешь из папки vkr/

CICIDS_FILES = [
    BASE / 'cicids2018' / 'friday_02_03.csv',
    BASE / 'cicids2018' / 'friday_16_02.csv',
    BASE / 'cicids2018' / 'wednesday_28_02.csv',
]
UNSW_FILES = [
    BASE / 'unsw_nb15' / 'UNSW-NB15_1.csv',
    BASE / 'unsw_nb15' / 'UNSW-NB15_2.csv',
    BASE / 'unsw_nb15' / 'UNSW-NB15_3.csv',
    BASE / 'unsw_nb15' / 'UNSW-NB15_4.csv',
]

# ─── Проверка CICIDS ─────────────────────────────────────────
print("=" * 50)
print("CICIDS 2018")
print("=" * 50)
dfs = []
for f in CICIDS_FILES:
    if f.exists():
        df = pd.read_csv(f, nrows=5000, low_memory=False)
        df.columns = df.columns.str.strip()
        dfs.append(df)
        print(f"✅ {f.name}  →  {df.shape}  |  колонок: {len(df.columns)}")
        print(f"   Метка: {df.columns[-1]}")
        print(f"   Классы: {df.iloc[:, -1].value_counts().to_dict()}\n")
    else:
        print(f"❌ Файл не найден: {f}")

# ─── Проверка UNSW ───────────────────────────────────────────
print("=" * 50)
print("UNSW-NB15")
print("=" * 50)
for f in UNSW_FILES:
    if f.exists():
        df = pd.read_csv(f, nrows=5000, low_memory=False)
        print(f"✅ {f.name}  →  {df.shape}")
        if 'label' in df.columns:
            print(f"   Классы: {df['label'].value_counts().to_dict()}\n")
        elif 'attack_cat' in df.columns:
            print(f"   Классы: {df['attack_cat'].value_counts().to_dict()}\n")
        else:
            print(f"   Столбцы: {list(df.columns[:10])}\n")
    else:
        print(f"❌ Файл не найден: {f}")

print("=" * 50)
print("Проверка завершена!")