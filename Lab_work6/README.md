## 1. Запустить vLLM на CPU

Команда выбирает образ под архитектуру компьютера \
При первом запуске vLLM скачает веса модели в кеш

```bash
ARCH=$(uname -m | sed 's/^aarch64$/arm64/')
mkdir -p "$HOME/.cache/huggingface/nlp-lab06"
docker run --rm -d --name vllm-lab06 \
  -p 127.0.0.1:8000:8000 --shm-size=4g \
  --cap-add SYS_NICE --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface/nlp-lab06:/root/.cache/huggingface" \
  -e VLLM_CPU_KVCACHE_SPACE=1 \
  "vllm/vllm-openai-cpu:v0.34.0-$ARCH" Qwen/Qwen2.5-1.5B-Instruct \
  --dtype=float16 --max-model-len=8192 --max-num-seqs=1 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser=hermes --api-key=dummy
```

Дождитесь `Application startup complete` в выводе `docker logs -f vllm-lab06`.

## 2. Запустить клиент

Выполните из корня репозитория.

```bash
cd Lab_work6
mvn -q compile exec:java
```

Для проверки `fetchURL` введите `Открой https://example.com/ и кратко перескажи текст страницы.`

`/exit` завершает клиент. \
`docker stop vllm-lab06` останавливает сервер.
