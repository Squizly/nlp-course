package lab;

import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.function.Consumer;

public final class Main {
    public static void main(String[] args) {
        try {
            ChatModel model = model();
            DebateMemory memory = new DebateMemory();
            Pipeline pipeline = new Pipeline(Agents.create(model), new WikipediaTools(), memory);
            chat(pipeline, memory);
        } catch (IllegalArgumentException e) {
            System.err.println("Укажите DEEPSEEK_API_KEY, https-адрес API и модель deepseek-flash в .env или окружении.");
            System.exit(2);
        } catch (IOException e) {
            System.err.println("Не удалось прочитать .env или консольный ввод.");
            System.exit(2);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            System.out.println("\nСлушание прервано.");
        }
    }

    private static ChatModel model() throws IOException {
        Map<String, String> local = new LinkedHashMap<>();
        Path envFile = Path.of(".env");
        if (Files.isRegularFile(envFile)) {
            for (String line : Files.readAllLines(envFile, StandardCharsets.UTF_8)) {
                if (!line.stripLeading().startsWith("#") && line.contains("=")) {
                    String[] assignment = line.split("=", 2);
                    String value = assignment[1].strip();
                    if (value.length() >= 2 && ((value.startsWith("\"") && value.endsWith("\""))
                            || (value.startsWith("'") && value.endsWith("'")))) {
                        value = value.substring(1, value.length() - 1);
                    }
                    local.put(assignment[0].strip(), value);
                }
            }
        }
        String apiKey = setting(local, "DEEPSEEK_API_KEY", "");
        String baseUrl = setting(local, "DEEPSEEK_BASE_URL", "https://api.deepseek.com");
        String model = setting(local, "DEEPSEEK_MODEL", "deepseek-flash");
        URI endpoint = URI.create(baseUrl);
        if (apiKey.isBlank() || !"deepseek-flash".equals(model) || !"https".equalsIgnoreCase(endpoint.getScheme())
                || endpoint.getHost() == null || endpoint.getRawUserInfo() != null
                || endpoint.getRawQuery() != null || endpoint.getRawFragment() != null) {
            throw new IllegalArgumentException("Invalid DeepSeek configuration");
        }
        return OpenAiChatModel.builder()
                .baseUrl(baseUrl)
                .apiKey(apiKey)
                .modelName(model)
                .customParameters(Map.of("thinking", Map.of("type", "disabled")))
                .responseFormat("json_object")
                .maxTokens(1_600)
                .timeout(Duration.ofSeconds(25))
                .maxRetries(1)
                .logRequests(false)
                .logResponses(false)
                .build();
    }

    private static String setting(Map<String, String> local, String key, String fallback) {
        return System.getenv().getOrDefault(key, local.getOrDefault(key, fallback)).strip();
    }

    private static void chat(Pipeline pipeline, DebateMemory memory) throws IOException, InterruptedException {
        System.out.println("""
                Асоциальный Linux-хейтер

                Суд объявляет слушание открытым.
                Свидетель, изложите ваши доводы в пользу Linux.
                Команды: /help
                """);
        System.out.println(memory.score());

        boolean debug = false;
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        while (true) {
            System.out.println("\nСвидетель >");
            System.out.flush();
            String line;
            do {
                line = input.readLine();
            } while (line != null && line.isBlank());
            if (line == null || line.strip().equalsIgnoreCase("/exit")) {
                System.out.println("Слушание закрыто.");
                return;
            }
            line = line.strip();
            switch (line.toLowerCase(Locale.ROOT)) {
                case "/help" -> System.out.println("""
                        /help   Справка
                        /reset  Сбросить историю и счёт
                        /debug  Показать или скрыть этапы пайплайна
                        /exit   Закрыть слушание""");
                case "/reset" -> {
                    memory.reset();
                    System.out.println("Архив закрыт. Новое слушание открыто.");
                }
                case "/debug" -> {
                    debug = !debug;
                    System.out.println(debug ? "Протокол этапов включён." : "Протокол этапов выключен.");
                }
                default -> {
                    if (line.startsWith("/")) {
                        System.out.println("Неизвестная команда. Список команд — /help.");
                        continue;
                    }
                    Consumer<String> trace = debug ? System.out::println : ignored -> { };
                    Pipeline.Round round = pipeline.hear(Pipeline.clip(line, 4_000), trace);
                    System.out.println("\nСуд >");
                    System.out.println(round.text());
                    if (!round.sources().isEmpty()) {
                        System.out.println("\nИсточники:");
                        round.sources().forEach((id, evidence) -> System.out.printf("%s. %s — %s%n",
                                id, Pipeline.withoutControls(evidence.title()), evidence.url()));
                    }
                    if (round.hasClaim()) {
                        System.out.println("\n" + memory.score());
                    }
                }
            }
        }
    }
}
