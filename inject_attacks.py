#!/usr/bin/env python3
# ============================================================
#  inject_attacks.py v4.0 — Универсальный инжектор атак
#  с разнообразными реалистичными IP-адресами
#
#  Использование:
#    python inject_attacks.py cicids portscan
#    python inject_attacks.py cicids ddos
#    python inject_attacks.py cicids botnet
#    python inject_attacks.py unsw <category>
#    python inject_attacks.py normal
#    python inject_attacks.py demo            ← для защиты
# ============================================================

import sys
import time
import random
import requests
import pandas as pd
import numpy as np
from pathlib import Path

API_URL = "http://127.0.0.1:5000"

# ============================================================
# ПУЛЫ РЕАЛИСТИЧНЫХ IP-АДРЕСОВ
# ============================================================

# Известные публичные IP-диапазоны атакующих (из реальных threat intelligence отчётов)
ATTACKER_RANGES = [
    # Botnet C&C серверы (популярные хостеры)
    ('45.142.213',  range(1, 254)),     # известный botnet
    ('185.220.101', range(1, 254)),     # Tor exit nodes
    ('194.34.132',  range(1, 254)),     # malicious hosting
    ('103.43.46',   range(1, 254)),     # Asia botnet
    ('46.166.139',  range(1, 254)),     # EU malicious
    ('109.236.92',  range(1, 254)),     # Russia/RU malicious
    ('212.193.30',  range(1, 254)),     # known scanners
    ('5.188.10',    range(1, 254)),     # bruteforce sources
    ('91.240.118',  range(1, 254)),     # SSH bruteforce
    ('218.92.0',    range(1, 254)),     # Chinese attackers
    # Cloud providers (often source of botnets)
    ('167.99.0',    range(1, 254)),     # DigitalOcean
    ('178.62.0',    range(1, 254)),     # DigitalOcean EU
    ('159.65.0',    range(1, 254)),     # DigitalOcean USA
    ('157.245.0',   range(1, 254)),     # DigitalOcean
    ('51.158.0',    range(1, 254)),     # Scaleway
    # CICIDS native (172.31.X.X — для совместимости с обучающими)
    ('172.31.70',   range(1, 254)),
    ('172.31.71',   range(1, 254)),
    # Test ranges (RFC 5737)
    ('198.51.100',  range(1, 254)),
    ('203.0.113',   range(1, 254)),
]

# Целевые серверы (имитация инфраструктуры компании)
SERVER_RANGES = [
    ('172.31.64',  range(2, 50)),       # web серверы
    ('172.31.65',  range(2, 50)),       # БД серверы
    ('172.31.66',  range(2, 50)),       # mail серверы
    ('10.0.1',     range(10, 50)),      # внутренние API
    ('10.0.2',     range(10, 50)),
    ('192.168.10', range(10, 50)),
    ('192.168.20', range(10, 50)),
]

# Клиентские IP (внутри сети)
CLIENT_RANGES = [
    ('172.31.67', range(2, 254)),
    ('172.31.68', range(2, 254)),
    ('172.31.69', range(2, 254)),
    ('10.0.10',   range(2, 254)),
    ('10.0.11',   range(2, 254)),
    ('192.168.1', range(100, 254)),
]

# Известные легитимные интернет-сервисы (для нормального трафика)
LEGITIMATE_SERVICES = [
    ('142.250.185', range(70, 80)),     # Google
    ('142.251.32',  range(1, 50)),      # Google
    ('13.107.42',   range(10, 20)),     # Microsoft
    ('52.84.150',   range(30, 50)),     # CloudFront
    ('151.101.1',   range(1, 100)),     # Fastly
    ('104.18.0',    range(1, 50)),      # Cloudflare
    ('157.240.241', range(30, 40)),     # Facebook
    ('8.8.8',       [8, 4]),            # Google DNS
    ('1.1.1',       [1, 2]),            # Cloudflare DNS
]


def random_ip_from(pool):
    """Случайный IP из заданного пула диапазонов."""
    prefix, hosts = random.choice(pool)
    host = random.choice(list(hosts))
    return f"{prefix}.{host}"


def random_attacker_ip():
    return random_ip_from(ATTACKER_RANGES)


def random_server_ip():
    return random_ip_from(SERVER_RANGES)


def random_client_ip():
    return random_ip_from(CLIENT_RANGES)


def random_legitimate_ip():
    return random_ip_from(LEGITIMATE_SERVICES)


# ============================================================
# ЗАГРУЗКА ОБРАЗЦОВ
# ============================================================
print("Загружаю образцы из тестового датасета...")

# Определяем какой test_sample использовать (invariant приоритетнее)
inv_path = Path('models_ip_invariant/test_sample.csv')
std_path = Path('models/test_sample.csv')

if inv_path.exists():
    test_data = pd.read_csv(inv_path)
    print(f"  ✅ models_ip_invariant/test_sample.csv ({len(test_data):,} строк)")
elif std_path.exists():
    test_data = pd.read_csv(std_path)
    print(f"  ✅ models/test_sample.csv ({len(test_data):,} строк)")
else:
    print("❌ Не найден test_sample.csv ни в одной из папок!")
    sys.exit(1)

attacks_pool = test_data[test_data['label'] == 1]
normal_pool  = test_data[test_data['label'] == 0]

print(f"  Атак в пуле  : {len(attacks_pool):,}")
print(f"  Нормальных   : {len(normal_pool):,}")

if len(attacks_pool) == 0:
    print("\n❌ В тестовых данных нет атак!")
    sys.exit(1)


# ============================================================
# ОТПРАВКА В FLASK
# ============================================================
def inject(samples: pd.DataFrame, feat_cols: list, attack_name: str,
            src_ip: str, dst_ip: str, dst_port: int, proto: int = 6):
    flows = []
    for _, row in samples.iterrows():
        features = {c: float(row[c]) for c in feat_cols}
        flows.append({
            'src':      src_ip,
            'dst':      f"{dst_ip}:{dst_port}",
            'src_port': random.randint(40000, 65000),
            'dst_port': dst_port,
            'proto':    proto,
            'features': features,
        })

    try:
        r = requests.post(f"{API_URL}/api/inject", json={
            'flows': flows,
            'attack_name': attack_name,
        }, timeout=10)
        if r.ok:
            return r.json()
        print(f"  ⚠️  HTTP {r.status_code}: {r.text[:200]}")
        return None
    except requests.exceptions.ConnectionError:
        print("\n❌ Не могу подключиться к Flask!")
        print("   Запусти Flask и попробуй снова.")
        sys.exit(1)


def get_features():
    """Список признаков (из загруженного датасета)."""
    return [c for c in test_data.columns if c != 'label']


# ============================================================
# CICIDS-АТАКИ
# ============================================================

def cicids_portscan(intensity=50, delay=0.2):
    """Port Scan — РАЗНЫЕ атакующие IP, РАЗНЫЕ цели."""
    print(f"\n🔍 [CICIDS] PORT SCAN ({intensity} потоков)")
    print(f"   Атака с множества IP на разные серверы\n")

    feat_cols = get_features()
    ports = [21, 22, 23, 25, 53, 80, 110, 143, 443, 445,
             1433, 3306, 3389, 5432, 8080, 8443, 5900, 6379, 27017]

    detected = 0
    seen_attackers = set()

    for i in range(intensity):
        s = attacks_pool.sample(n=1)
        # КАЖДЫЙ раз НОВЫЙ атакующий и НОВАЯ цель
        attacker = random_attacker_ip()
        target = random_server_ip()
        port = random.choice(ports + [random.randint(1000, 65000)])
        seen_attackers.add(attacker.rsplit('.', 1)[0])  # подсеть атакующего

        r = inject(s, feat_cols, 'CICIDS-PortScan',
                   attacker, target, port)
        if r: detected += r.get('detected', 0)

        if (i + 1) % 10 == 0:
            print(f"   {i+1}/{intensity} | "
                  f"уникальных подсетей: {len(seen_attackers)} | "
                  f"обнаружено: {detected}")
        time.sleep(delay)

    print(f"\n   ✅ Обнаружено {detected}/{intensity} ({detected/intensity*100:.0f}%)")
    print(f"   Использовано {len(seen_attackers)} разных подсетей атакующих")


def cicids_ddos(intensity=100, delay=0.05):
    """DDoS — много атакующих IP → 1 сервер."""
    print(f"\n💥 [CICIDS] DDoS ({intensity} потоков)")
    feat_cols = get_features()

    # ОДНА жертва — много атакующих
    target = random_server_ip()
    target_port = random.choice([80, 443, 8080])
    print(f"   Жертва: {target}:{target_port}")
    print(f"   Источники: множество подсетей ботнета\n")

    detected = 0
    for i in range(intensity):
        s = attacks_pool.sample(n=1)
        # КАЖДЫЙ запрос с НОВОГО атакующего
        attacker = random_attacker_ip()
        r = inject(s, feat_cols, 'CICIDS-DDoS',
                   attacker, target, target_port)
        if r: detected += r.get('detected', 0)

        if (i + 1) % 20 == 0:
            print(f"   {i+1}/{intensity} | обнаружено: {detected}")
        time.sleep(delay)

    print(f"\n   ✅ Обнаружено {detected}/{intensity} ({detected/intensity*100:.0f}%)")


def cicids_botnet(intensity=60, delay=0.15):
    """Botnet — заражённые клиенты внутри сети → внешние C&C."""
    print(f"\n🤖 [CICIDS] BOTNET C2 ({intensity} потоков)")
    feat_cols = get_features()

    # Несколько разных C&C серверов
    cc_servers = [random_attacker_ip() for _ in range(3)]
    cc_ports = [6667, 8333, 31337, 4444, 1337, 9999, 7777]
    print(f"   C&C серверы: {cc_servers}")
    print(f"   Заражённые клиенты: множество внутренних IP\n")

    detected = 0
    for i in range(intensity):
        s = attacks_pool.sample(n=1)
        # КАЖДЫЙ запрос с НОВОГО заражённого клиента
        infected = random_client_ip()
        cc = random.choice(cc_servers)
        port = random.choice(cc_ports)
        r = inject(s, feat_cols, 'CICIDS-Botnet',
                   infected, cc, port)
        if r: detected += r.get('detected', 0)

        if (i + 1) % 10 == 0:
            print(f"   {i+1}/{intensity} | обнаружено: {detected}")
        time.sleep(delay)

    print(f"\n   ✅ Обнаружено {detected}/{intensity} ({detected/intensity*100:.0f}%)")


# ============================================================
# UNSW-АТАКИ
# ============================================================

def unsw_attack(attack_cat: str, intensity=50, delay=0.15):
    """UNSW-атака с разнообразными IP."""
    cat_info = {
        'Exploits':       ('🎯', 'Exploits', [445, 3389, 21, 1433]),
        'Reconnaissance': ('🔭', 'Reconnaissance', [22, 21, 23, 80]),
        'DoS':            ('💥', 'DoS', [80, 443, 53]),
        'Fuzzers':        ('🌀', 'Fuzzers', [80, 443, 25]),
        'Generic':        ('🔓', 'Generic', [443, 80]),
        'Worms':          ('🐛', 'Worms', [445, 139, 135]),
        'Backdoor':       ('🚪', 'Backdoor', [1337, 4444, 31337]),
        'Shellcode':      ('📜', 'Shellcode', [31337, 4444, 5555]),
        'Analysis':       ('🔍', 'Analysis', [21, 80, 443]),
    }

    icon, descr, possible_ports = cat_info.get(
        attack_cat, ('⚠️', attack_cat, [80]))

    print(f"\n{icon} [UNSW-NB15] {descr} ({intensity} потоков)")
    print(f"   Множественные источники атак на разные цели\n")

    feat_cols = get_features()
    detected = 0
    seen_attackers = set()

    for i in range(intensity):
        s = attacks_pool.sample(n=1)
        # РАЗНЫЕ атакующие и цели
        attacker = random_attacker_ip()
        victim = random_server_ip()
        port = random.choice(possible_ports)
        seen_attackers.add(attacker.rsplit('.', 1)[0])

        r = inject(s, feat_cols, f'UNSW-{attack_cat}',
                   attacker, victim, port)
        if r: detected += r.get('detected', 0)

        if (i + 1) % 10 == 0:
            print(f"   {i+1}/{intensity} | "
                  f"подсетей: {len(seen_attackers)} | "
                  f"обнаружено: {detected}")
        time.sleep(delay)

    rate = detected / intensity * 100
    print(f"\n   ✅ Обнаружено {detected}/{intensity} ({rate:.0f}%)")
    print(f"   {len(seen_attackers)} разных подсетей атакующих")


# ============================================================
# ФОНОВЫЙ ТРАФИК
# ============================================================

def normal_traffic(count=30, delay=0.3):
    """Легитимный трафик к известным сервисам."""
    print(f"\n📡 NORMAL TRAFFIC ({count} потоков)\n")
    feat_cols = get_features()

    for i in range(count):
        s = normal_pool.sample(n=1)
        src = random_client_ip()
        # Часто к реальным сервисам, иногда внутри сети
        if random.random() < 0.7:
            dst = random_legitimate_ip()
            port = random.choice([80, 443, 53])
        else:
            dst = random_server_ip()
            port = random.choice([22, 3306, 5432, 6379])

        inject(s, feat_cols, 'Normal', src, dst, port)

        if (i + 1) % 10 == 0:
            print(f"   {i+1}/{count}")
        time.sleep(delay)

    print(f"\n   ✅ Завершено ({count})")


# ============================================================
# СЦЕНАРИИ
# ============================================================

def run_cicids_all():
    print("\n" + "="*60)
    print("  🎯 ВСЕ АТАКИ CICIDS 2018")
    print("="*60)
    cicids_portscan(intensity=40)
    time.sleep(3)
    cicids_ddos(intensity=80)
    time.sleep(3)
    cicids_botnet(intensity=50)
    print("\n  ✅ CICIDS-демонстрация завершена\n")


def run_unsw_all():
    print("\n" + "="*60)
    print("  🎯 ВСЕ АТАКИ UNSW-NB15")
    print("="*60)
    for cat in ['Reconnaissance', 'Fuzzers', 'Exploits', 'DoS', 'Generic']:
        unsw_attack(cat, intensity=30, delay=0.12)
        time.sleep(2)
    print("\n  ✅ UNSW-демонстрация завершена\n")


def run_full_demo():
    print("\n" + "="*60)
    print("  🎓 ПОЛНАЯ ДЕМОНСТРАЦИЯ ДЛЯ ЗАЩИТЫ ДИПЛОМА")
    print("="*60)
    print("  Сценарий: норма → CICIDS → норма → UNSW")
    print("  IP-адреса максимально разнообразны")
    print("="*60)
    input("\n  Нажми Enter для старта...")

    print("\n━━━━ ЭТАП 1: Фоновый трафик ━━━━")
    normal_traffic(15, delay=0.3)
    time.sleep(3)

    print("\n━━━━ ЭТАП 2: Атаки CICIDS 2018 ━━━━")
    cicids_portscan(intensity=30, delay=0.15)
    time.sleep(2)
    cicids_ddos(intensity=60, delay=0.06)
    time.sleep(2)
    cicids_botnet(intensity=40, delay=0.12)

    print("\n━━━━ ЭТАП 3: Возврат к норме ━━━━")
    normal_traffic(10, delay=0.3)
    time.sleep(3)

    print("\n━━━━ ЭТАП 4: Атаки UNSW-NB15 ━━━━")
    for cat in ['Reconnaissance', 'Exploits', 'DoS', 'Generic']:
        unsw_attack(cat, intensity=25, delay=0.12)
        time.sleep(2)

    print("\n" + "="*60)
    print("  ✅ ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("="*60)
    print("  В dashboard ты увидишь:")
    print("    • Десятки разных подсетей атакующих")
    print("    • Реалистичные IP (45.142.X.X, 185.220.X.X, и т.д.)")
    print("    • Внутренние клиенты (172.31.67-69.X)")
    print("    • Целевые серверы (172.31.64-66.X, 10.0.1-2.X)")
    print("="*60)


# ============================================================
# MAIN
# ============================================================
def print_usage():
    print("""
Использование:
  python inject_attacks.py cicids portscan       — Port Scan
  python inject_attacks.py cicids ddos           — DDoS
  python inject_attacks.py cicids botnet         — Botnet
  python inject_attacks.py cicids all            — Все CICIDS

  python inject_attacks.py unsw reconnaissance   — UNSW: разведка
  python inject_attacks.py unsw exploits         — UNSW: эксплойты
  python inject_attacks.py unsw dos              — UNSW: DoS
  python inject_attacks.py unsw fuzzers          — UNSW: fuzzing
  python inject_attacks.py unsw generic          — UNSW: универсальные
  python inject_attacks.py unsw worms            — UNSW: черви
  python inject_attacks.py unsw backdoor         — UNSW: бэкдоры
  python inject_attacks.py unsw shellcode        — UNSW: shellcode
  python inject_attacks.py unsw analysis         — UNSW: анализ
  python inject_attacks.py unsw all              — Все UNSW

  python inject_attacks.py normal                — Фоновый трафик
  python inject_attacks.py demo                  — ПОЛНЫЙ сценарий
""")


if __name__ == '__main__':
    print("="*60)
    print("  🛡️  Attack Injector v4.0 — diverse IPs")
    print(f"  API: {API_URL}")
    print(f"  IP-пулов: {len(ATTACKER_RANGES)} атакующих, "
          f"{len(SERVER_RANGES)} серверов, "
          f"{len(CLIENT_RANGES)} клиентов")
    print("="*60)

    if len(sys.argv) < 2:
        print_usage()
        sys.exit(0)

    cmd = sys.argv[1].lower()

    if cmd == 'cicids':
        if len(sys.argv) < 3: print_usage(); sys.exit(0)
        sub = sys.argv[2].lower()
        if sub == 'portscan':  cicids_portscan()
        elif sub == 'ddos':    cicids_ddos()
        elif sub == 'botnet':  cicids_botnet()
        elif sub == 'all':     run_cicids_all()
        else: print(f"❌ Неизвестная CICIDS-атака: {sub}")

    elif cmd == 'unsw':
        if len(sys.argv) < 3: print_usage(); sys.exit(0)
        sub = sys.argv[2].lower()
        cats = {
            'reconnaissance': 'Reconnaissance', 'exploits': 'Exploits',
            'dos': 'DoS', 'fuzzers': 'Fuzzers', 'generic': 'Generic',
            'worms': 'Worms', 'backdoor': 'Backdoor',
            'shellcode': 'Shellcode', 'analysis': 'Analysis',
        }
        if sub == 'all': run_unsw_all()
        elif sub in cats: unsw_attack(cats[sub])
        else: print(f"❌ Неизвестная UNSW-атака: {sub}")

    elif cmd == 'normal':
        normal_traffic(30)

    elif cmd == 'demo':
        run_full_demo()

    else:
        print(f"❌ Неизвестная команда: {cmd}")
        print_usage()
