import dev.langchain4j.http.client.jdk.JdkHttpClient;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.chat.request.ToolChoice;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.openai.OpenAiChatRequestParameters;
import dev.langchain4j.service.AiServices;

import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Scanner;

public class Main {

    public static void main(String[] args) {
        OpenAiChatModel model = OpenAiChatModel.builder()
                .httpClientBuilder(JdkHttpClient.builder()
                        .httpClientBuilder(HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)))
                .defaultRequestParameters(OpenAiChatRequestParameters.builder()
                        .toolChoice(ToolChoice.AUTO)
                        .build())
                .baseUrl(System.getenv().getOrDefault("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
                .apiKey("dummy")
                .modelName("Qwen/Qwen2.5-1.5B-Instruct")
                .timeout(Duration.ofMinutes(30))
                .temperature(0.0)
                .maxTokens(384)
                .build();

        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(6);
        Agent agent = AiServices.builder(Agent.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .tools(new UrlTool())
                .maxToolCallingRoundTrips(3)
                .build();

        System.out.println("Чат с Qwen. Для выхода введите /exit.");
        try (Scanner input = new Scanner(System.in, StandardCharsets.UTF_8)) {
            while (true) {
                System.out.println("Вы:");
                if (!input.hasNextLine()) {
                    break;
                }

                String message = input.nextLine().trim().strip();
                if (message.equals("/exit")) {
                    break;
                }
                if (message.isEmpty()) {
                    continue;
                }

                try {
                    System.out.println("Qwen: " + agent.chat(message));
                } catch (RuntimeException e) {
                    System.err.println("Ошибка запроса к vLLM: " + e.getMessage());
                }
            }
        }
    }
}
