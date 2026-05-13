import pandas as pd
from pathlib import Path

# Официальные названия 49 столбцов UNSW-NB15
UNSW_COLUMNS = [
    'srcip', 'sport', 'dstip', 'dsport', 'proto',
    'state', 'dur', 'sbytes', 'dbytes', 'sttl',
    'dttl', 'sloss', 'dloss', 'service', 'Sload',
    'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin',
    'stcpb', 'dtcpb', 'smeansz', 'dmeansz', 'trans_depth',
    'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime',
    'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat',
    'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd',
    'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst',
    'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm',
    'ct_dst_sport_ltm', 'ct_dst_src_ltm',
    'attack_cat',   # тип атаки (строка)
    'label'         # 0 = нормальный, 1 = атака
]

BASE = Path('data/unsw_nb15')

dfs = []
for i in range(1, 5):
    f = BASE / f'UNSW-NB15_{i}.csv'
    df = pd.read_csv(f, header=None, names=UNSW_COLUMNS, low_memory=False)
    dfs.append(df)
    print(f"✅ UNSW-NB15_{i}.csv  →  {df.shape}")
    print(f"   Классы label     : {df['label'].value_counts().to_dict()}")
    print(f"   Классы attack_cat: {df['attack_cat'].value_counts().head(5).to_dict()}\n")

# Объединяем все 4 файла в один
df_unsw = pd.concat(dfs, ignore_index=True)
print(f"Итого UNSW-NB15: {df_unsw.shape}")
print(f"Все классы атак:\n{df_unsw['attack_cat'].value_counts()}")

# Сохраняем объединённый файл
df_unsw.to_csv('data/unsw_nb15/unsw_combined.csv', index=False)
print("\n✅ Сохранено: data/unsw_nb15/unsw_combined.csv")