"""
bot.py — Telegram-бот для цветизации чёрно-белых фотографий.

Стек: aiogram 3.x (asyncio), модель Zhang et al. через colorizer.py

Команды:
    /start — приветствие
    /help  — справка

Обработка сообщений:
    Фото → цветизация → отправка результата
"""

import asyncio
import io
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    Message,
)

from colorizer import colorize_image

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Токен бота
BOT_TOKEN = "8697534068:AAH-5vqQ544PPEqdAf7eySI6f6uQKpbZK7Y"

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


# ─── Handlers ────────────────────────────────────────────────────────────────

@dp.message(Command("start"))
async def cmd_start(message: Message) -> None:
    await message.answer(
        "👋 Привет! Я бот для цветизации чёрно-белых фотографий.\n\n"
        "📸 Просто отправь мне чёрно-белое фото, и я сделаю его цветным "
        "с помощью нейронной сети.\n\n"
        "ℹ️ /help — справка"
    )


@dp.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "🎨 <b>Как пользоваться ботом:</b>\n\n"
        "1. Отправь чёрно-белое фото (как фото, не как файл)\n"
        "2. Подожди несколько секунд\n"
        "3. Получи цветной результат!\n\n"
        "<b>Технология:</b> модель Colorful Image Colorization "
        "(Zhang et al., ECCV 2016) — свёрточная нейросеть, "
        "обученная предсказывать цвета по яркостному каналу изображения.\n\n"
        "⚠️ Лучше всего работает с портретами, архитектурой и пейзажами.",
        parse_mode="HTML",
    )


@dp.message(F.photo)
async def handle_photo(message: Message) -> None:
    """Принимает фото, цветизирует и отправляет результат."""
    # Уведомляем пользователя, что обрабатываем
    processing_msg = await message.answer("⏳ Обрабатываю фото, подожди...")

    try:
        # Скачиваем фото в наивысшем разрешении
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        file_bytes = await bot.download_file(file.file_path)
        image_data = file_bytes.read()

        logger.info(
            f"Получено фото от {message.from_user.id}, "
            f"размер {len(image_data)} байт"
        )

        # Запускаем цветизацию в отдельном потоке (CPU-задача)
        loop = asyncio.get_event_loop()
        result_bytes = await loop.run_in_executor(
            None, colorize_image, image_data
        )

        # Отправляем результат
        await message.answer_photo(
            BufferedInputFile(result_bytes, filename="colorized.png"),
            caption="🎨 Готово! Цветизация выполнена нейронной сетью.",
        )

        logger.info(f"Результат отправлен пользователю {message.from_user.id}")

    except FileNotFoundError as e:
        logger.error(f"Файлы модели не найдены: {e}")
        await message.answer(
            "❌ Ошибка: файлы модели не найдены на сервере. "
            "Обратитесь к разработчику."
        )
    except Exception as e:
        logger.error(f"Ошибка при цветизации: {e}", exc_info=True)
        await message.answer(
            "😕 Что-то пошло не так при обработке фото.\n"
            "Попробуй ещё раз или отправь другое изображение."
        )
    finally:
        # Удаляем сообщение «Обрабатываю...»
        await processing_msg.delete()


@dp.message(F.document)
async def handle_document(message: Message) -> None:
    """Обрабатывает случай, когда фото отправлено как файл."""
    await message.answer(
        "📎 Ты отправил файл, а не фото.\n"
        "Пожалуйста, отправь изображение именно как <b>фото</b> "
        "(без галочки «Отправить как файл»).",
        parse_mode="HTML",
    )


@dp.message()
async def handle_other(message: Message) -> None:
    """Реагирует на все остальные типы сообщений."""
    await message.answer(
        "📸 Отправь мне чёрно-белое фото, и я его раскрашу!\n"
        "ℹ️ /help — справка"
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

async def main() -> None:
    logger.info("Бот запускается...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
