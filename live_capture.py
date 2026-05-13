# ============================================================
#  live_capture.py — Захват сетевого трафика в реальном времени
#  Извлекает признаки совместимые с CICFlowMeter (CICIDS 2018)
#
#  Требования:
#    sudo pip install scapy
#    sudo python live_capture.py   (нужны root-права)
#
#  Linux: дополнительно может потребоваться libpcap
#    sudo apt-get install libpcap-dev
#  macOS: предустановлен
# ============================================================

import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

try:
    from scapy.all import sniff, IP, TCP, UDP, Raw
    from scapy.all import get_if_list, conf
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False
    print("⚠️  Scapy не установлен. Запусти: pip install scapy")


# ============================================================
# СТРУКТУРА FLOW (поток пакетов между двумя хостами)
# ============================================================

@dataclass
class Flow:
    """Сетевой поток — пара (src_ip, src_port, dst_ip, dst_port, protocol)."""
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: int           # 6 = TCP, 17 = UDP

    start_time: float = field(default_factory=time.time)
    last_time:  float = field(default_factory=time.time)

    # Forward direction (src → dst)
    fwd_packets: list = field(default_factory=list)
    fwd_lengths: list = field(default_factory=list)
    fwd_iat:     list = field(default_factory=list)
    fwd_psh_flags: int = 0
    fwd_urg_flags: int = 0
    fwd_header_len: int = 0
    fwd_last_time: float = 0

    # Backward direction (dst → src)
    bwd_packets: list = field(default_factory=list)
    bwd_lengths: list = field(default_factory=list)
    bwd_iat:     list = field(default_factory=list)
    bwd_psh_flags: int = 0
    bwd_urg_flags: int = 0
    bwd_header_len: int = 0
    bwd_last_time: float = 0

    # Флаги TCP (для всего потока)
    fin_count: int = 0
    syn_count: int = 0
    rst_count: int = 0
    psh_count: int = 0
    ack_count: int = 0
    urg_count: int = 0
    cwe_count: int = 0
    ece_count: int = 0

    init_fwd_win: int = -1
    init_bwd_win: int = -1


# ============================================================
# СБОРЩИК ПОТОКОВ
# ============================================================

class FlowCollector:
    """Собирает пакеты в потоки и извлекает признаки."""

    FLOW_TIMEOUT = 3.0  # секунды до завершения потока

    def __init__(self, on_flow_ready=None):
        self.flows = {}                 # активные потоки
        self.lock = threading.Lock()
        self.on_flow_ready = on_flow_ready
        self.packet_count = 0
        self.flow_count = 0
        self.running = False
        self._cleanup_thread = None

    def _get_flow_key(self, packet) -> Optional[tuple]:
        """Создаёт уникальный ключ потока (учитывает обе стороны)."""
        if not packet.haslayer(IP):
            return None

        ip = packet[IP]
        proto = ip.proto

        if packet.haslayer(TCP):
            t = packet[TCP]
            sport, dport = t.sport, t.dport
        elif packet.haslayer(UDP):
            u = packet[UDP]
            sport, dport = u.sport, u.dport
        else:
            return None

        # Нормализуем направление (меньший IP первым)
        if (ip.src, sport) < (ip.dst, dport):
            return (ip.src, sport, ip.dst, dport, proto), True   # forward
        else:
            return (ip.dst, dport, ip.src, sport, proto), False  # backward

    def process_packet(self, packet):
        """Обработка одного пакета."""
        self.packet_count += 1

        result = self._get_flow_key(packet)
        if result is None:
            return

        key, is_forward = result
        now = time.time()
        pkt_len = len(packet)

        with self.lock:
            if key not in self.flows:
                self.flows[key] = Flow(
                    src_ip=key[0], src_port=key[1],
                    dst_ip=key[2], dst_port=key[3],
                    protocol=key[4])
                self.flow_count += 1

            flow = self.flows[key]
            flow.last_time = now

            # TCP флаги
            if packet.haslayer(TCP):
                tcp = packet[TCP]
                flags = tcp.flags

                if flags & 0x01: flow.fin_count += 1
                if flags & 0x02: flow.syn_count += 1
                if flags & 0x04: flow.rst_count += 1
                if flags & 0x08: flow.psh_count += 1
                if flags & 0x10: flow.ack_count += 1
                if flags & 0x20: flow.urg_count += 1
                if flags & 0x40: flow.ece_count += 1
                if flags & 0x80: flow.cwe_count += 1

                # Window size
                if is_forward and flow.init_fwd_win == -1:
                    flow.init_fwd_win = tcp.window
                elif not is_forward and flow.init_bwd_win == -1:
                    flow.init_bwd_win = tcp.window

            # Forward/backward сбор
            if is_forward:
                flow.fwd_packets.append(now)
                flow.fwd_lengths.append(pkt_len)
                if flow.fwd_last_time > 0:
                    flow.fwd_iat.append(now - flow.fwd_last_time)
                flow.fwd_last_time = now
                if packet.haslayer(TCP):
                    flow.fwd_header_len += packet[TCP].dataofs * 4
                    if packet[TCP].flags & 0x08: flow.fwd_psh_flags += 1
                    if packet[TCP].flags & 0x20: flow.fwd_urg_flags += 1
            else:
                flow.bwd_packets.append(now)
                flow.bwd_lengths.append(pkt_len)
                if flow.bwd_last_time > 0:
                    flow.bwd_iat.append(now - flow.bwd_last_time)
                flow.bwd_last_time = now
                if packet.haslayer(TCP):
                    flow.bwd_header_len += packet[TCP].dataofs * 4
                    if packet[TCP].flags & 0x08: flow.bwd_psh_flags += 1
                    if packet[TCP].flags & 0x20: flow.bwd_urg_flags += 1

            # Завершаем поток если есть FIN или RST
            if packet.haslayer(TCP):
                flags = packet[TCP].flags
                if (flags & 0x01) or (flags & 0x04):  # FIN or RST
                    self._finalize_flow(key)

    def _finalize_flow(self, key):
        """Завершает поток и вызывает callback."""
        if key not in self.flows:
            return
        flow = self.flows.pop(key)
        features = self.extract_features(flow)
        if self.on_flow_ready:
            self.on_flow_ready(flow, features)

    def extract_features(self, flow: Flow) -> dict:
        """
        Извлекает 78 признаков совместимых с CICFlowMeter.
        Имена соответствуют столбцам CICIDS 2018.
        """
        def safe(arr, fn, default=0):
            return fn(arr) if len(arr) > 0 else default

        duration = max((flow.last_time - flow.start_time) * 1_000_000, 1)  # μs
        total_fwd = len(flow.fwd_packets)
        total_bwd = len(flow.bwd_packets)
        total_pkts = total_fwd + total_bwd

        fwd_total_bytes = sum(flow.fwd_lengths)
        bwd_total_bytes = sum(flow.bwd_lengths)
        total_bytes = fwd_total_bytes + bwd_total_bytes

        all_lengths = flow.fwd_lengths + flow.bwd_lengths
        flow_iat = []
        all_times = sorted(flow.fwd_packets + flow.bwd_packets)
        for i in range(1, len(all_times)):
            flow_iat.append(all_times[i] - all_times[i-1])

        return {
            'Dst Port':            flow.dst_port,
            'Protocol':            flow.protocol,
            'Flow Duration':       int(duration),
            'Tot Fwd Pkts':        total_fwd,
            'Tot Bwd Pkts':        total_bwd,
            'TotLen Fwd Pkts':     fwd_total_bytes,
            'TotLen Bwd Pkts':     float(bwd_total_bytes),
            'Fwd Pkt Len Max':     safe(flow.fwd_lengths, max),
            'Fwd Pkt Len Min':     safe(flow.fwd_lengths, min),
            'Fwd Pkt Len Mean':    safe(flow.fwd_lengths, np.mean),
            'Fwd Pkt Len Std':     safe(flow.fwd_lengths, np.std),
            'Bwd Pkt Len Max':     safe(flow.bwd_lengths, max),
            'Bwd Pkt Len Min':     safe(flow.bwd_lengths, min),
            'Bwd Pkt Len Mean':    safe(flow.bwd_lengths, np.mean),
            'Bwd Pkt Len Std':     safe(flow.bwd_lengths, np.std),
            'Flow Byts/s':         total_bytes / (duration / 1_000_000),
            'Flow Pkts/s':         total_pkts / (duration / 1_000_000),
            'Flow IAT Mean':       safe(flow_iat, np.mean) * 1_000_000,
            'Flow IAT Std':        safe(flow_iat, np.std)  * 1_000_000,
            'Flow IAT Max':        safe(flow_iat, max)     * 1_000_000,
            'Flow IAT Min':        safe(flow_iat, min)     * 1_000_000,
            'Fwd IAT Tot':         sum(flow.fwd_iat) * 1_000_000,
            'Fwd IAT Mean':        safe(flow.fwd_iat, np.mean) * 1_000_000,
            'Fwd IAT Std':         safe(flow.fwd_iat, np.std)  * 1_000_000,
            'Fwd IAT Max':         safe(flow.fwd_iat, max)     * 1_000_000,
            'Fwd IAT Min':         safe(flow.fwd_iat, min)     * 1_000_000,
            'Bwd IAT Tot':         sum(flow.bwd_iat) * 1_000_000,
            'Bwd IAT Mean':        safe(flow.bwd_iat, np.mean) * 1_000_000,
            'Bwd IAT Std':         safe(flow.bwd_iat, np.std)  * 1_000_000,
            'Bwd IAT Max':         safe(flow.bwd_iat, max)     * 1_000_000,
            'Bwd IAT Min':         safe(flow.bwd_iat, min)     * 1_000_000,
            'Fwd PSH Flags':       flow.fwd_psh_flags,
            'Bwd PSH Flags':       flow.bwd_psh_flags,
            'Fwd URG Flags':       flow.fwd_urg_flags,
            'Bwd URG Flags':       flow.bwd_urg_flags,
            'Fwd Header Len':      flow.fwd_header_len,
            'Bwd Header Len':      flow.bwd_header_len,
            'Fwd Pkts/s':          total_fwd / (duration / 1_000_000),
            'Bwd Pkts/s':          total_bwd / (duration / 1_000_000),
            'Pkt Len Min':         safe(all_lengths, min),
            'Pkt Len Max':         safe(all_lengths, max),
            'Pkt Len Mean':        safe(all_lengths, np.mean),
            'Pkt Len Std':         safe(all_lengths, np.std),
            'Pkt Len Var':         safe(all_lengths, np.var),
            'FIN Flag Cnt':        flow.fin_count,
            'SYN Flag Cnt':        flow.syn_count,
            'RST Flag Cnt':        flow.rst_count,
            'PSH Flag Cnt':        flow.psh_count,
            'ACK Flag Cnt':        flow.ack_count,
            'URG Flag Cnt':        flow.urg_count,
            'CWE Flag Count':      flow.cwe_count,
            'ECE Flag Cnt':        flow.ece_count,
            'Down/Up Ratio':       int(total_bwd / max(total_fwd, 1)),
            'Pkt Size Avg':        total_bytes / max(total_pkts, 1),
            'Fwd Seg Size Avg':    fwd_total_bytes / max(total_fwd, 1),
            'Bwd Seg Size Avg':    bwd_total_bytes / max(total_bwd, 1),
            'Fwd Byts/b Avg':      0,   # subflow features (требуют доп.логики)
            'Fwd Pkts/b Avg':      0,
            'Fwd Blk Rate Avg':    0,
            'Bwd Byts/b Avg':      0,
            'Bwd Pkts/b Avg':      0,
            'Bwd Blk Rate Avg':    0,
            'Subflow Fwd Pkts':    total_fwd,
            'Subflow Fwd Byts':    fwd_total_bytes,
            'Subflow Bwd Pkts':    total_bwd,
            'Subflow Bwd Byts':    bwd_total_bytes,
            'Init Fwd Win Byts':   max(flow.init_fwd_win, 0),
            'Init Bwd Win Byts':   max(flow.init_bwd_win, 0),
            'Fwd Act Data Pkts':   total_fwd,
            'Fwd Seg Size Min':    safe(flow.fwd_lengths, min),
            'Active Mean':         0,
            'Active Std':          0,
            'Active Max':          0,
            'Active Min':          0,
            'Idle Mean':           0,
            'Idle Std':            0,
            'Idle Max':            0,
            'Idle Min':            0,
        }

    def cleanup_old_flows(self):
        """Завершает потоки по таймауту."""
        while self.running:
            time.sleep(1)
            now = time.time()
            with self.lock:
                expired = [k for k, f in self.flows.items()
                           if now - f.last_time > self.FLOW_TIMEOUT]
                for key in expired:
                    self._finalize_flow(key)

    def start(self, interface=None):
        """Запуск захвата (требует sudo)."""
        if not SCAPY_AVAILABLE:
            raise RuntimeError("Scapy не установлен")

        self.running = True
        self._cleanup_thread = threading.Thread(
            target=self.cleanup_old_flows, daemon=True)
        self._cleanup_thread.start()

        print(f"📡 Захват трафика начат на интерфейсе: "
              f"{interface or 'ВСЕ'}")

        sniff(iface=interface,
              prn=self.process_packet,
              store=False,
              stop_filter=lambda x: not self.running)

    def stop(self):
        """Остановка захвата."""
        self.running = False
        # Завершаем все активные потоки
        with self.lock:
            keys = list(self.flows.keys())
            for key in keys:
                self._finalize_flow(key)


# ============================================================
# СПИСОК ДОСТУПНЫХ ИНТЕРФЕЙСОВ
# ============================================================

def list_interfaces():
    """Возвращает список доступных сетевых интерфейсов."""
    if not SCAPY_AVAILABLE:
        return []
    return get_if_list()


# ============================================================
# CLI-ТЕСТ
# ============================================================

if __name__ == '__main__':
    if not SCAPY_AVAILABLE:
        print("❌ Scapy не установлен")
        exit(1)

    print("Доступные интерфейсы:")
    for iface in list_interfaces():
        print(f"  - {iface}")

    print("\nТестовый запуск (Ctrl+C для остановки)...")

    def on_flow(flow, features):
        print(f"\n📦 Поток завершён: "
              f"{flow.src_ip}:{flow.src_port} → "
              f"{flow.dst_ip}:{flow.dst_port} "
              f"[{flow.protocol}]")
        print(f"   Пакетов: {len(flow.fwd_packets) + len(flow.bwd_packets)}")
        print(f"   Длительность: {features['Flow Duration']/1_000_000:.2f} сек")
        print(f"   Байт всего: {features['TotLen Fwd Pkts'] + features['TotLen Bwd Pkts']:.0f}")

    collector = FlowCollector(on_flow_ready=on_flow)
    try:
        collector.start()
    except KeyboardInterrupt:
        print("\n\n🛑 Остановка...")
        collector.stop()
        print(f"   Обработано пакетов: {collector.packet_count}")
        print(f"   Создано потоков   : {collector.flow_count}")
