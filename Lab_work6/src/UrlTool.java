import dev.langchain4j.agent.tool.P;
import dev.langchain4j.agent.tool.Tool;
import org.jsoup.Connection;
import org.jsoup.Jsoup;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Locale;

public class UrlTool {

    private static final int MAX_BODY_BYTES = 256 * 1024;
    private static final int MAX_TEXT_LENGTH = 2000;

    @Tool(name = "fetchURL", value = "Fetches a web page by its URL and returns its text.")
    public String fetchURL(@P("The page address, with or without http:// or https://") String url) {

        if (url == null || url.isBlank()) {
            return "Адрес страницы не указан.";
        }

        url = url.strip();
        if (!url.contains("://")) {
            url = "https://" + url;
        }

        try {
            Connection.Response response = Jsoup.connect(url)
                    .timeout(15_000)
                    .maxBodySize(MAX_BODY_BYTES)
                    .ignoreContentType(true)
                    .execute();

            String contentType = response.contentType();
            String mediaType = contentType == null
                    ? ""
                    : contentType.split(";", 2)[0].strip().toLowerCase(Locale.ROOT);
            System.err.printf("fetchURL: %s (%s)%n", response.url(), mediaType);

            if (!isText(mediaType)) {
                response.bodyStream().close();
                String type = mediaType.isEmpty() ? "не указан" : mediaType;
                return "Ресурс нельзя прочитать как текст (Content-Type: " + type + "). "
                        + "Подумай ещё раз хорошенько и попроси ссылку на текстовую страницу.";
            }

            String text = switch (mediaType) {
                case "text/html", "application/xhtml+xml" -> response.parse().body().text();
                default -> response.body().strip();
            };
            if (text.isEmpty()) {
                return "Страница не содержит текста.";
            }
            if (text.codePointCount(0, text.length()) > MAX_TEXT_LENGTH) {
                return text.substring(0, text.offsetByCodePoints(0, MAX_TEXT_LENGTH)) + "…";
            }
            return text;
        } catch (IOException | UncheckedIOException | IllegalArgumentException e) {
            System.err.printf("fetchURL: %s (%s)%n", url, e.getMessage());
            return "Не удалось получить страницу: " + e.getMessage();
        }
    }

    private static boolean isText(String mediaType) {
        return mediaType.startsWith("text/")
                || mediaType.endsWith("+json")
                || mediaType.endsWith("+xml")
                || switch (mediaType) {
                    case "application/json", "application/xml", "application/javascript",
                         "application/yaml", "application/toml" -> true;
                    default -> false;
                };
    }
}
