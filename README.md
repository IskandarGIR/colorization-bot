# 🎨 Colorization Bot

Telegram-бот для цветизации чёрно-белых фотографий на основе нейронной сети.

**Курсовая работа по дисциплине «Глубокое обучение»**
Студент: Гайнетдинов Искандар Райханович
Группа: 5130904/20105

---

## Модель

Используется предобученная модель **Colorful Image Colorization** (Zhang et al., ECCV 2016).

Архитектура: свёрточная нейросеть в цветовом пространстве CIE Lab.
- Вход: L-канал (яркость)
- Выход: предсказанные ab-каналы (цвет), 313 цветовых бинов

## Стек

| Компонент | Технология |
|-----------|-----------|
| Бот | aiogram 3.x |
| Нейросеть | OpenCV DNN (Caffe) |
| Язык | Python 3.10+ |

## Запуск

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Скачать файлы модели
python download_model.py

# 3. Задать токен бота
export BOT_TOKEN=ваш_токен_от_BotFather

# 4. Запустить
python bot.py
```

## Структура проекта

```
colorization_bot/
├── bot.py              # Telegram-бот (aiogram 3)
├── colorizer.py        # Модуль цветизации (Zhang et al.)
├── download_model.py   # Скрипт загрузки весов модели
├── requirements.txt
├── README.md
└── models/             # Файлы модели (скачиваются отдельно)
    ├── colorization_deploy_v2.prototxt
    ├── colorization_release_v2.caffemodel
    └── pts_in_hull.npy
```

## Ссылки

- [Статья Zhang et al. 2016](https://arxiv.org/abs/1603.08511)
- [Официальный репозиторий модели](https://github.com/richzhang/colorization)
- [Документация aiogram 3](https://docs.aiogram.dev/)
