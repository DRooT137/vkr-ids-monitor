#!/usr/bin/env python3
# ============================================================
#  simulate_attacks.py — Имитация атак для демонстрации IDS
#
#  ⚠️  ВНИМАНИЕ: ВСЕ атаки идут ТОЛЬКО на localhost (127.0.0.1)
#  Использование против чужих систем НЕЗАКОННО!
#
#  Запуск:
#    sudo python simulate_attacks.py portscan
#    sudo python simulate_attacks.py synflood
#    sudo python simulate_attacks.py bruteforce
#    sudo python simulate_attacks.py all       (всё подряд)
# ============================================================

import sys
import time
import socket
import threading
import random
import subprocess
from pathlib import Path

try:
    from scapy.all import IP, TCP, send, RandShort
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False


TARGET = "127.0.0.1"   # ТОЛЬКО localhost!


# ============================================================
# 1. PORT SCAN — сканирование портов
# ============================================================
def attack_portscan(target=TARGET, ports=range(1, 1001), delay=0.005):
    """
    Имитация Port Scan атаки (TCP SYN scan).
    Открывает много TCP соединений на разные порты.
    """
    print(f"\n🔍 PORT SCAN на {target}")
    print(f"   Сканирую порты 1-{max(ports)}, задержка {delay}s")
    print("   Watch dashboard → должны появиться много потоков с разными dst_port\n")

    opened = []
    for port in ports:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.1)
            result = s.connect_ex((target, port))
            if result == 0:
                opened.append(port)
                print(f"   ✅ Порт {port} открыт")
            s.close()
        except Exception:
            pass
        time.sleep(delay)

    print(f"\n   Сканирование завершено. Найдено открытых: {len(opened)}")
    if opened:
        print(f"   Открытые порты: {opened[:20]}")


# ============================================================
# 2. SYN FLOOD — DDoS атака
# ============================================================
def attack_synflood(target=TARGET, port=80, count=500, delay=0.001):
    """
    Имитация SYN Flood атаки (DDoS).
    Отправляет много SYN-пакетов без завершения handshake.
    """
    if not SCAPY_AVAILABLE:
        print("❌ Для SYN Flood нужен scapy. Используем альтернативу через сокеты.")
        attack_synflood_socket(target, port, count, delay)
        return

    print(f"\n💥 SYN FLOOD на {target}:{port}")
    print(f"   Отправляю {count} SYN-пакетов")
    print("   Watch dashboard → резкий всплеск пакетов, SYN-флаг\n")

    for i in range(count):
        # Случайный source port
        src_port = random.randint(1024, 65535)
        # Случайный source IP (имитация распределённой атаки)
        src_ip = f"10.0.0.{random.randint(1, 254)}"

        # SYN-пакет
        pkt = IP(src=src_ip, dst=target) / TCP(
            sport=src_port, dport=port, flags="S", seq=random.randint(1000, 999999))

        send(pkt, verbose=False)

        if (i + 1) % 50 == 0:
            print(f"   Отправлено {i+1}/{count} пакетов")
        time.sleep(delay)

    print(f"\n   ✅ Атака завершена ({count} пакетов)")


def attack_synflood_socket(target, port, count, delay):
    """Альтернатива SYN Flood через множественные сокеты."""
    print(f"\n💥 TCP FLOOD на {target}:{port} (через сокеты)")
    print(f"   Открываю {count} соединений\n")

    sockets = []
    for i in range(count):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.2)
            s.connect_ex((target, port))
            sockets.append(s)
            if (i + 1) % 50 == 0:
                print(f"   Открыто {i+1}/{count} соединений")
        except Exception:
            pass
        time.sleep(delay)

    print(f"\n   ✅ Атака завершена. Закрываю соединения...")
    for s in sockets:
        try: s.close()
        except: pass


# ============================================================
# 3. BRUTE FORCE — перебор паролей
# ============================================================
def attack_bruteforce(target=TARGET, port=22, count=100, delay=0.05):
    """
    Имитация Brute Force атаки.
    Множественные попытки подключения к одному порту.
    """
    print(f"\n🔑 BRUTE FORCE на {target}:{port}")
    print(f"   {count} попыток подключения с задержкой {delay}s")
    print("   Watch dashboard → много потоков с одинаковым dst_port\n")

    for i in range(count):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.2)
            s.connect_ex((target, port))
            # Имитация попытки логина — отправляем мусор
            try:
                s.send(b"INVALID_LOGIN\r\n")
                s.recv(1024)
            except:
                pass
            s.close()

            if (i + 1) % 20 == 0:
                print(f"   Попыток: {i+1}/{count}")
        except Exception as e:
            pass
        time.sleep(delay)

    print(f"\n   ✅ Brute force завершён ({count} попыток)")


# ============================================================
# 4. ВСЕ АТАКИ ПОДРЯД (для демонстрации на защите)
# ============================================================
def attack_all():
    """Запуск всех 3 атак с паузами между ними."""
    print("\n" + "="*60)
    print("  🎯 ДЕМОНСТРАЦИОННЫЙ СЦЕНАРИЙ ДЛЯ ЗАЩИТЫ")
    print("="*60)
    print("  Будут выполнены 3 атаки последовательно.")
    print("  Между ними 10 секунд пауза для наблюдения в дашборде.")
    print("="*60)

    input("\n  Нажми Enter чтобы начать первую атаку (Port Scan)...")
    attack_portscan(ports=range(1, 501), delay=0.003)

    print("\n  ⏸  Пауза 10 сек для наблюдения в дашборде...")
    time.sleep(10)

    input("\n  Нажми Enter для второй атаки (TCP Flood)...")
    attack_synflood_socket(TARGET, 80, count=300, delay=0.002)

    print("\n  ⏸  Пауза 10 сек...")
    time.sleep(10)

    input("\n  Нажми Enter для третьей атаки (Brute Force)...")
    attack_bruteforce(TARGET, 22, count=100, delay=0.05)

    print("\n" + "="*60)
    print("  ✅ ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("="*60)
    print("  Проверь dashboard:")
    print("   • Метрика 'Атак' должна показать большое число")
    print("   • % атак вырос")
    print("   • В таблице видны строки помеченные красным")
    print("="*60)


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nИспользование:")
        print("  python simulate_attacks.py portscan    — Сканирование портов")
        print("  python simulate_attacks.py synflood    — SYN Flood (DDoS)")
        print("  python simulate_attacks.py bruteforce  — Brute Force")
        print("  python simulate_attacks.py all         — Все 3 подряд")
        print("\n⚠️  Для SYN Flood нужен sudo:")
        print("  sudo python simulate_attacks.py synflood")
        sys.exit(0)

    cmd = sys.argv[1].lower()

    print("\n" + "="*60)
    print(f"  🛡️  IDS Attack Simulator — для дипломной демонстрации")
    print(f"  Цель: {TARGET} (только localhost!)")
    print("="*60)

    if cmd == 'portscan':
        attack_portscan()
    elif cmd == 'synflood':
        attack_synflood()
    elif cmd == 'bruteforce':
        attack_bruteforce()
    elif cmd == 'all':
        attack_all()
    else:
        print(f"❌ Неизвестная команда: {cmd}")
        print("   Используй: portscan, synflood, bruteforce, all")
