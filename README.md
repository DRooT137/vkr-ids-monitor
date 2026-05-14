# 🛡️ Network Anomaly Detection IDS

Выпускная квалификационная работа: **Обнаружение аномалий в сетевом трафике с использованием методов глубокого обучения**

> Программа: Data Science PRO · Тема: Cybersecurity & Network Security

## 📊 Описание

Web-приложение для обнаружения сетевых атак в реальном времени на основе ансамбля из 4 моделей машинного и глубокого обучения:

- **Random Forest** — supervised baseline
- **XGBoost** — градиентный бустинг (F1=1.0 на CICIDS 2018)
- **Autoencoder** — unsupervised обнаружение zero-day атак
- **LSTM** — анализ временных последовательностей

## 🎯 Возможности

- 🌐 Захват сетевого трафика в реальном времени (Scapy)
- 📊 Симуляция из тестовых датасетов
- 📁 Анализ CSV-файлов
- 🔬 Сравнение моделей с метриками F1, ROC-AUC, FPR
- 🚨 Инжектор атак для демонстрации

## 📈 Результаты

| Модель | F1 CICIDS | F1 UNSW |
|--------|-----------|---------|
| Random Forest | 0.9999 | 0.9557 |
| XGBoost | 1.0000 | 0.9670 |
| LSTM | 0.9872 | 0.8484 |
| Autoencoder | 0.6485 | 0.6756 |

## 🚀 Запуск

```bash
# Установка зависимостей
pip install -r requirements.txt

# Обучение моделей
python save_models.py

# Запуск web-приложения (с захватом трафика — sudo)
sudo $(which python) app_flask.py

# Открыть http://127.0.0.1:5000
```

## 📂 Структура проекта
vkr/
├── data/                    # Датасеты (не в репо)
├── models/                  # Обученные модели
├── plots/                   # Графики
├── results/                 # CSV-результаты
├── templates/               # HTML
├── static/                  # CSS, JS
├── eda.py                   # Разведочный анализ
├── train*.py                # Скрипты обучения
├── app_flask.py             # Backend
├── live_capture.py          # Захват трафика
└── inject_attacks.py        # Инжектор атак

## 📚 Датасеты

- **CICIDS 2018** — https://www.unb.ca/cic/datasets/ids-2018.html
- **UNSW-NB15** — https://research.unsw.edu.au/projects/unsw-nb15-dataset

## 🛠 Технологии

Python · TensorFlow · scikit-learn · XGBoost · Flask · Scapy · Chart.js

## 📜 Лицензия

MIT
