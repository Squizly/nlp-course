import dev.langchain4j.model.openai.OpenAiChatModel;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Locale;
import java.util.Set;

public final class Main {
    private static final Set<String> EXIT = Set.of("выход", "exit", "quit");
    private static final int MAX_INPUT = 2400;

    public static void main(String[] args) throws IOException {
        String modelName = env("MODEL_NAME", "qwen2.5:7b");
        OpenAiChatModel model;
        try {
            model = connectModel(modelName);
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            return;
        }

        var debate = new Debate(new DebateAgents(model), new Wikipedia());
        System.out.println("Linux против Windows | " + modelName);
        System.out.println("Вводите утверждения о Linux. Для выхода напишите «выход».");

        var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        while (true) {
            System.out.print("\nВы: ");
            System.out.flush();
            String line = input.readLine();
            if (line == null || EXIT.contains(line.strip().toLowerCase(Locale.ROOT))) {
                System.out.println("Заседание закрыто. Windows отправляется ставить обновления.");
                return;
            }
            if (line.isBlank()) {
                continue;
            }
            if (line.length() > MAX_INPUT) {
                System.out.println("Сократите реплику до " + MAX_INPUT + " символов.");
                continue;
            }
            try {
                System.out.println("\nБот: " + debate.reply(line.strip()));
            } catch (RuntimeException e) {
                // Исключения HTTP-клиента модели могут содержать настройки подключения.
                System.err.println("\nСбой модели (" + e.getClass().getSimpleName()
                        + "). Проверьте, что сервер запущен и модель доступна.");
            }
        }
    }

    private static OpenAiChatModel connectModel(String modelName) {
        String baseUrl = env("MODEL_BASE_URL", "http://127.0.0.1:11434/v1");
        URI endpoint = URI.create(baseUrl);
        String host = endpoint.getHost();
        boolean local = host != null && Set.of("localhost", "127.0.0.1", "[::1]")
                .contains(host.toLowerCase(Locale.ROOT));
        if (host == null || endpoint.getUserInfo() != null || endpoint.getQuery() != null
                || endpoint.getFragment() != null
                || !("https".equalsIgnoreCase(endpoint.getScheme())
                || local && "http".equalsIgnoreCase(endpoint.getScheme()))) {
            throw new IllegalArgumentException("Укажите корректный MODEL_BASE_URL. Для облака используйте HTTPS.");
        }
        String key = env("MODEL_API_KEY", "");
        if (!local && key.isEmpty()) {
            throw new IllegalArgumentException("Для облачной модели задайте MODEL_API_KEY.");
        }
        return OpenAiChatModel.builder()
                .baseUrl(baseUrl)
                .modelName(modelName)
                .apiKey(local && key.isEmpty() ? "ollama" : key)
                .temperature(0.0)
                .timeout(Duration.ofSeconds(90))
                .maxRetries(0)
                .build();
    }

    private static String env(String name, String fallback) {
        String value = System.getenv(name);
        return value == null || value.isBlank() ? fallback : value.strip();
    }
}
