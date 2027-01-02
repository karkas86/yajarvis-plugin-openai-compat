# OpenAI-совместимая LLM для YaJarvis

Плагин подключает к [YaJarvis](https://github.com/newfpv/YaJarvis) текстовую модель через OpenAI-совместимый API: DeepSeek, OpenRouter, Ollama и другие. Основан на [плагине AntikFull](https://github.com/AntikFull/yajarvis-plugin-openai-compat) (MIT).

## Что исправлено в 1.1.2
- Аргументы инструментов передаются ядру JSON-строкой: раньше любая команда завершалась ошибкой «Неверный вызов инструмента от плагина».
- Восстановлен русский текст.
- Для DeepSeek отключён режим рассуждений.

## Установка
Скачайте из Releases `jarvis-plugin-armv7.zip` (или `arm64`) и загрузите в панели колонки.

## Настройки
- Base URL: `https://api.deepseek.com/v1`
- Модель: `deepseek-flash`
- API-ключ вводится только в панели. Не добавляйте его в репозиторий.
