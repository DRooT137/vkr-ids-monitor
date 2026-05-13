# 🛡️ IDS Monitor — Flask Web (надёжная версия)

После проблем со Streamlit — переход на классический Flask. Простой, стабильный, работает на любой системе.

---

## 📁 Структура файлов

В папку `vkr/` положи:

```
vkr/
├── app_flask.py          ← Flask backend
├── live_capture.py       ← Scapy захват (уже есть)
├── save_models.py        ← Сохранение моделей (уже есть)
│
├── templates/
│   └── index.html        ← Главная страница
├── static/
│   ├── style.css         ← Стили
│   └── app.js            ← Frontend логика
│
└── models/               ← Обученные модели
```

---

## 🚀 Установка и запуск

### 1. Установи Flask

```bash
cd /home/lex/Загрузки/vkr
source VKR/bin/activate
pip install flask
```

### 2. Создай папки и положи файлы

```bash
mkdir -p templates static
# Скопируй index.html в templates/
# Скопируй style.css и app.js в static/
```

### 3a. Запуск БЕЗ захвата живого трафика

```bash
python app_flask.py
```

Открой: **http://127.0.0.1:5000**

### 3b. Запуск С захватом живого трафика

```bash
sudo $(which python) app_flask.py
```

Или с явным путём:
```bash
sudo /home/lex/Загрузки/vkr/VKR/bin/python app_flask.py
```

---

## ✨ Преимущества Flask-версии перед Streamlit

| Аспект | Streamlit | Flask |
|---|---|---|
| Стабильность | Зависает | ✅ Работает |
| WebSocket | Требуется | ❌ Не нужен |
| Скорость | Медленный | ✅ Быстрый |
| Кастомизация | Ограничена | ✅ Полная |
| HTML/CSS контроль | Минимальный | ✅ Полный |
| Дипломный вид | Прототип | ✅ Production |

---

## 🎯 4 режима работы

### 🌐 Live Capture
- Захват трафика через Scapy с любого интерфейса
- Прогноз 4 моделями в реальном времени
- Обновление каждые 2 секунды
- Метрики: потоков, пакетов, атак, активных потоков

### 📊 Симуляция
- Поток событий из тестового датасета
- Настраиваемый размер батча
- FPR в реальном времени

### 📁 Загрузка файла
- Загрузка CSV через drag-and-drop
- Анализ всеми моделями + ансамбль
- Подробная статистика

### 🔬 Сравнение моделей
- F1, ROC-AUC, FPR на N тестовых записях
- Бар-чарт результатов
- Готовые цифры для диплома

---

## 🧪 Тестирование

### Тест без захвата

```bash
python app_flask.py
```

Открой http://127.0.0.1:5000 — должна загрузиться страница за 1-2 секунды.

### Тест захвата

```bash
# Терминал 1
sudo $(which python) app_flask.py

# Терминал 2 — генерация трафика
curl https://example.com
ping -c 5 8.8.8.8
```

В дашборде должны появиться потоки.

---

## 🐛 Решение проблем

**"command not found: python"** под sudo:
```bash
sudo /home/lex/Загрузки/vkr/VKR/bin/python app_flask.py
```

**"No module named flask"**:
```bash
source VKR/bin/activate
pip install flask
```

**Порт 5000 занят**:
В `app_flask.py` найди и измени:
```python
app.run(host='127.0.0.1', port=5001, ...)
```

**Не работает live capture**:
- Запусти через sudo
- Проверь установлен ли scapy: `pip install scapy`
- На Linux: `sudo apt-get install libpcap-dev`

---

## 💎 Что это даёт для диплома

**Глава 5 «Программная реализация»** теперь содержит:

1. **REST API на Flask** — 8 endpoints (status, live, sim, compare, upload)
2. **Single-page application** — HTML + JavaScript с Chart.js
3. **Real-time мониторинг** через polling (более надёжно чем WebSocket)
4. **Захват трафика** через Scapy с CICFlowMeter-совместимым извлечением признаков
5. **Ансамбль моделей** с majority voting

Это профессиональная архитектура микросервиса — комиссия оценит. 🚀
