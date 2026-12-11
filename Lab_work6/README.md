## Запуск

Команды выполняются в bash из каталога с `compose.yaml`.

1. Запустить сервер:

   ```bash
   docker compose up -d --wait vllm
   ```

2. Проверить сервер через curl:

   ```bash
   curl -fsS http://127.0.0.1:8000/v1/chat/completions \
     -H 'Authorization: Bearer dummy' \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "Qwen/Qwen2.5-1.5B-Instruct",
       "messages": [
         {"role": "user", "content": "Say hello in one sentence"}
       ],
       "max_tokens": 32
     }'
   ```

3. Запустить чат:

   ```bash
   docker compose run --rm --build client
   ```

   Примеры запросов:

   - `Открой https://example.com/ и кратко перескажи текст страницы.` — модель вызывает `fetchURL`
   - `Открой https://httpbin.org/image/png и скажи, что вернул сайт.` — сайт возвращает `image/png`, тул сообщает модели, что ресурс бинарный.

   Выход из чата: `/exit`.

4. Остановить контейнеры:

   ```bash
   docker compose down
   ```