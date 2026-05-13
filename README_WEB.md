# 🛡️ IDS Monitor — Web с захватом живого трафика

Веб-интерфейс мониторинга сетевого трафика **с захватом пакетов в реальном времени**.

---

## 🚀 Установка для Linux/Mac

```bash
# 1. Зависимости
pip install streamlit plotly scikit-learn xgboost tensorflow imbalanced-learn joblib scapy

# 2. Linux: дополнительно libpcap
sudo apt-get install libpcap-dev

# 3. Обучить модели (один раз)
python save_models.py

# 4. Запуск С захватом живого трафика
sudo streamlit run app.py
```

> ⚠️ **sudo обязателен** — без root Scapy не может слушать сетевые интерфейсы

---

## 🌐 Как работает Live Capture

```
Сетевой интерфейс (Wi-Fi/Ethernet)
        ↓ пакеты
Scapy sniff() — захват
        ↓
FlowCollector — группировка в потоки (src/dst IP+port+protocol)
        ↓ завершение по FIN/RST или таймауту 60 сек
Feature Extraction — 78 признаков CICFlowMeter
        ↓ батч 20 потоков
StandardScaler → RF/XGB/AE/LSTM → Ensemble
        ↓
Streamlit Dashboard (1 Hz)
```

---

## 🧪 Тестирование

### Тест модуля захвата отдельно

```bash
sudo python live_capture.py
```

Должен показать:
```
📦 Поток завершён: 192.168.1.5:54321 → 142.250.x.x:443 [6]
   Пакетов: 12, Длительность: 0.45с, Байт: 4523
```

### Генерация трафика

В отдельном терминале:
```bash
curl https://example.com
ping -c 5 8.8.8.8
for i in {1..20}; do curl -s https://example.com > /dev/null & done
```

### Имитация атак (⚠️ только на разрешённых целях!)

```bash
# Port scan
sudo nmap -sS -p 1-100 127.0.0.1

# Лучше: nikto на localhost-сервер для проверки
sudo nmap -sV -O 127.0.0.1
```

---

## 🐛 Решение проблем

| Проблема | Решение |
|---|---|
| Permission denied | `sudo streamlit run app.py` |
| No module 'scapy' | `pip install scapy` |
| Нет потоков 5+ сек | Открой любой сайт в браузере |
| Слишком мало потоков | Уменьши `FLOW_TIMEOUT = 10.0` в live_capture.py |
| Модели не найдены | `python save_models.py` |

---

## 📂 Структура проекта

```
vkr/
├── data/                    # датасеты
├── models/                  # обученные модели
├── plots/ · results/        # графики и таблицы
│
├── eda.py · train*.py       # эксперименты (Этапы 3-6)
├── final_comparison.py      # сводная аналитика (Этап 7)
│
├── save_models.py           # сохранение моделей
├── live_capture.py          # 🆕 захват живого трафика (Scapy)
├── app.py                   # 🆕 web-приложение (5 режимов)
│
├── введение_диплом.md
├── ХРОНОЛОГИЯ_ПРОЕКТА.md
└── README_WEB.md
```

---

## 💎 Что это даёт для диплома

**Глава 5 «Программная реализация»** — полностью покрыта:

1. **Backend** — Scapy + CICFlowMeter-совместимое извлечение признаков
2. **ML inference** — 4 модели + ансамбль в реальном времени
3. **Frontend** — Streamlit дашборд с 5 режимами работы

**Демонстрация на защите:**
1. `sudo streamlit run app.py`
2. Выбор интерфейса Wi-Fi
3. Открыть YouTube → видишь потоки
4. `sudo nmap -sS 127.0.0.1` → модели срабатывают
5. Объясняешь почему каждая модель так решила

Это превращает дипломную работу из академического исследования в **боевой инструмент SOC-аналитика**.

---

## 🔮 Возможные улучшения

- ⏰ Алертинг по email/Telegram при обнаружении атак
- 🌍 GeoIP на карте мира
- 💾 Запись подозрительных потоков в PCAP
- 🔐 Интеграция с MISP/OpenCTI (Threat Intelligence)
- 📊 PostgreSQL вместо in-memory storage
