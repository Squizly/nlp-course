Нужны JDK 17+, Maven и Ollama.

- Запустить сервер Ollama — `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`
- Скачать модель — `ollama pull qwen2.5:7b`.

- Выбрать другую модель Ollama — скачать её через `ollama pull <имя:тег>` и в `src/Main.java` заменить `qwen2.5:7b` в строке `env("MODEL_NAME", "qwen2.5:7b")` на то же `имя:тег`

- Собрать и запустить чат из папки — `mvn -q compile exec:java`.

- Отправить тезис о Linux — ввести его после `Вы:` и нажать `Enter`.
- Выйти — `выход` или `exit`.
