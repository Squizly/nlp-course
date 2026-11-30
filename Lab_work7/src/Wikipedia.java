import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.jsoup.Jsoup;

import java.io.IOException;
import java.net.URI;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.Pattern;

/** Клиент MediaWiki с кешем и лимитом запросов на один ход чата. */
final class Wikipedia {
    static final int MAX_LINKS = 3;
    private static final int SEARCH_RESULTS = 3;
    // Три тезиса, для каждого до трёх поисков и шести чтений.
    private static final int MAX_REQUESTS = 27;
    private static final int PASSAGE_LENGTH = 650;
    private static final int PASSAGE_OVERLAP = 100;
    private static final int RANKED_PASSAGES = 3;
    private static final String ENGLISH = "en.wikipedia.org";
    private static final Pattern WEB_LINK = Pattern.compile(
            "(?i)(?<![\\p{L}\\p{N}.@])(?:https?://|(?:[a-z0-9-]+\\.)+[a-z]{2,63}"
                    + "(?=[:/?#\\s.,!?;()\\[\\]»]|$))[^\\s<>\"'\\[\\]{}«»]*");
    private static final Pattern EDITION = Pattern.compile("([a-z0-9-]+)(?:\\.m)?\\.wikipedia\\.org");
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]{3,}");
    private static final Set<String> COMMON_WORDS = Set.of("linux", "windows", "microsoft", "ядро",
            "kernel", "может", "поддерживает", "поддержка", "только", "работает", "имеет",
            "the", "and", "for", "can", "with", "как", "для", "это");

    private final HttpClient client = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(5))
            .followRedirects(HttpClient.Redirect.NEVER)
            .build();
    private final ObjectMapper json = new ObjectMapper();
    private final String userAgent = "NlpLinuxWindowsLab/1.0 (" + contact() + ")";

    record Source(String title, String url, List<String> passages) {}
    record Research(List<Source> sources, String problem) {}

    private record Article(String title, String url, String text) {
        Source forClaim(String terms, String platform) {
            return new Source(title, url, relevantPassages(text, terms, platform));
        }
    }

    static List<URI> linksIn(String text) {
        var links = new LinkedHashSet<URI>();
        var matches = WEB_LINK.matcher(text);
        while (matches.find()) {
            String link = matches.group().replaceFirst("[.,!?;:]+$", "");
            long extra = link.chars().filter(c -> c == ')').count()
                    - link.chars().filter(c -> c == '(').count();
            while (extra-- > 0 && link.endsWith(")")) {
                link = link.substring(0, link.length() - 1);
            }
            try {
                URI uri = URI.create(link.contains("://") ? link : "https://" + link);
                if (wikiHost(uri) != null) {
                    links.add(uri);
                }
            } catch (IllegalArgumentException ignored) {
                // Некорректный URL не отправляется по сети.
            }
        }
        return List.copyOf(links);
    }

    static String withoutLinks(String text) {
        return WEB_LINK.matcher(text).replaceAll(" ").strip();
    }

    private static String wikiHost(URI url) {
        String host = url.getHost();
        if (host == null || url.getUserInfo() != null
                || (url.getPort() != -1 && url.getPort() != 443 && url.getPort() != 80)) {
            return null;
        }
        host = host.toLowerCase(Locale.ROOT).replaceFirst("\\.$", "");
        if (host.equals("wikipedia.org") || host.equals("www.wikipedia.org")) {
            return ENGLISH;
        }
        var edition = EDITION.matcher(host);
        return edition.matches() ? edition.group(1) + ".wikipedia.org" : null;
    }

    Turn startTurn() {
        return new Turn();
    }

    final class Turn {
        private final Map<URI, JsonNode> responses = new HashMap<>();
        private final Map<String, String> throttled = new HashMap<>();
        private int requests;

        Research search(String searchQuery, String terms, String platform) {
            JsonNode results;
            try {
                results = request(ENGLISH, "action=query&list=search&srnamespace=0"
                        + "&srlimit=" + SEARCH_RESULTS + "&srsearch=" + encode(searchQuery))
                        .path("query").path("search");
            } catch (IOException e) {
                return new Research(List.of(), e.getMessage());
            }
            if (!results.isArray()) {
                return new Research(List.of(), "MediaWiki вернула неполный результат поиска");
            }

            var sources = new ArrayList<Source>();
            String problem = "";
            for (JsonNode result : results) {
                int pageId = result.path("pageid").asInt();
                try {
                    readArticle(ENGLISH, "pageids=" + pageId)
                            .map(article -> article.forClaim(terms, platform))
                            .ifPresent(sources::add);
                } catch (IOException e) {
                    problem = e.getMessage();
                }
            }
            return new Research(List.copyOf(sources), problem);
        }

        Research readLinks(List<URI> links, String terms, String platform) {
            var sources = new ArrayList<Source>();
            String problem = "";
            for (URI url : links.stream().limit(MAX_LINKS).toList()) {
                try {
                    readLink(url).map(article -> article.forClaim(terms, platform)).ifPresent(sources::add);
                } catch (IOException e) {
                    problem = e.getMessage();
                }
            }
            return new Research(sources.stream().distinct().toList(), problem);
        }

        private Optional<Article> readLink(URI url) throws IOException {
            String host = wikiHost(url);
            if (host == null) {
                return Optional.empty();
            }
            Map<String, String> params = queryParams(url);
            String revision = params.getOrDefault("oldid", "");
            if (revision.matches("[1-9][0-9]{0,18}")) {
                return readRevision(host, revision);
            }
            String pageId = params.getOrDefault("curid", "");
            if (pageId.matches("[1-9][0-9]{0,18}")) {
                return readArticle(host, "pageids=" + pageId);
            }
            String path = url.getPath();
            String title = path.startsWith("/wiki/") ? path.substring(6) : params.getOrDefault("title", "");
            if (title.isBlank()) {
                return Optional.empty();
            }
            return readArticle(host, "titles=" + encode(title.replace('_', ' ')));
        }

        private Optional<Article> readArticle(String host, String pageSelector) throws IOException {
            JsonNode response = request(host, "action=query&prop=extracts%7Cinfo&explaintext=1"
                    + "&inprop=url&redirects=1&" + pageSelector);
            if (response.path("error").path("code").asText().equals("missingtitle")) {
                return Optional.empty();
            }
            JsonNode pages = response.path("query").path("pages");
            if (!pages.isArray() || pages.isEmpty()) {
                throw new IOException("MediaWiki не вернула данные статьи");
            }
            JsonNode page = pages.get(0);
            if (page.has("missing") || page.has("invalid") || page.path("ns").asInt(-1) != 0) {
                return Optional.empty();
            }
            String title = page.path("title").asText();
            String text = page.path("extract").asText();
            String url = page.path("fullurl").asText();
            if (title.isBlank() || text.isBlank() || url.isBlank()) {
                throw new IOException("MediaWiki вернула статью без текста или адреса");
            }
            return Optional.of(new Article(title, url, text));
        }

        private Optional<Article> readRevision(String host, String revision) throws IOException {
            JsonNode page = request(host, "action=parse&oldid=" + revision + "&prop=text").path("parse");
            if (!page.isObject()) {
                return Optional.empty();
            }
            var html = Jsoup.parse(page.path("text").asText());
            html.select("table, .reflist, .references, .mw-editsection").remove();
            String text = String.join("\n", html.select("h2, h3, p, li").eachText());
            if (text.isBlank()) {
                throw new IOException("MediaWiki вернула версию статьи без текста");
            }
            return Optional.of(new Article(page.path("title").asText(),
                    "https://" + host + "/w/index.php?oldid=" + revision, text));
        }

        private JsonNode request(String host, String params) throws IOException {
            URI uri = URI.create("https://" + host + "/w/api.php?format=json&formatversion=2&maxlag=5&" + params);
            if (responses.containsKey(uri)) {
                return responses.get(uri);
            }
            if (throttled.containsKey(host)) {
                throw new IOException(throttled.get(host));
            }
            if (requests >= MAX_REQUESTS) {
                throw new IOException("достигнут лимит запросов к Википедии");
            }
            requests++;
            var request = HttpRequest.newBuilder(uri)
                    .timeout(Duration.ofSeconds(10))
                    .header("User-Agent", userAgent)
                    .header("Accept", "application/json")
                    .GET().build();
            HttpResponse<String> response;
            try {
                response = client.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Проверка прервана", e);
            } catch (IOException e) {
                throw new IOException("не удалось связаться с " + host);
            }

            int status = response.statusCode();
            if (status != 200) {
                String error = host + " ответила HTTP " + status;
                if (status == 429 || status == 503) {
                    throttled.put(host, error);
                }
                throw new IOException(error);
            }
            JsonNode data;
            try {
                data = json.readTree(response.body());
            } catch (IOException e) {
                throw new IOException("MediaWiki вернула некорректный JSON");
            }
            if (data == null || !data.isObject()) {
                throw new IOException("MediaWiki вернула неожиданный формат");
            }
            if (data.has("error")) {
                String code = data.path("error").path("code").asText("unknown");
                if (code.equals("nosuchrevid") || code.equals("missingtitle")) {
                    return data;
                }
                String error = "MediaWiki сообщила об ошибке " + code;
                if (code.equals("maxlag") || code.equals("ratelimited")) {
                    throttled.put(host, error);
                }
                throw new IOException(error);
            }
            responses.put(uri, data);
            return data;
        }
    }

    private static List<String> relevantPassages(String text, String terms, String platform) {
        var parts = new ArrayList<String>();
        for (String paragraph : text.split("\\R+")) {
            String remaining = paragraph.strip().replaceAll("\\s+", " ");
            while (remaining.length() > PASSAGE_LENGTH) {
                int cut = remaining.lastIndexOf(' ', PASSAGE_LENGTH);
                if (cut < 400) {
                    cut = PASSAGE_LENGTH;
                }
                parts.add(remaining.substring(0, cut));
                // Перекрытие сохраняет контекст для фраз на границе фрагментов.
                int overlap = remaining.indexOf(' ', cut - PASSAGE_OVERLAP);
                int nextStart = overlap < 0 || overlap > cut ? cut : overlap;
                remaining = remaining.substring(nextStart).strip();
            }
            if (!remaining.isBlank()) {
                parts.add(remaining);
            }
        }
        if (parts.isEmpty()) {
            return List.of();
        }
        Set<String> keywords = keywords(terms);
        var ranked = parts.stream().skip(1)
                .filter(part -> part.length() >= 35)
                .sorted(Comparator.comparingInt((String part) -> score(part, keywords, platform)).reversed())
                .limit(RANKED_PASSAGES)
                .toList();
        var excerpt = new LinkedHashSet<String>();
        excerpt.addAll(ranked);
        excerpt.add(parts.get(0));
        return List.copyOf(excerpt);
    }

    static Set<String> keywords(String terms) {
        Set<String> keywords = new HashSet<>();
        var words = WORD.matcher(terms.toLowerCase(Locale.ROOT));
        while (words.find()) {
            String word = words.group();
            if (!COMMON_WORDS.contains(word)) {
                keywords.add(word);
            }
        }
        return keywords;
    }

    private static int score(String part, Set<String> terms, String platform) {
        String lower = part.toLowerCase(Locale.ROOT);
        int score = part.contains(platform) ? 6 : 0;
        for (String term : terms) {
            if (lower.contains(term)) {
                score += 3;
            } else if (term.length() > 6 && lower.contains(term.substring(0, term.length() - 2))) {
                score++;
            }
        }
        return score;
    }

    private static Map<String, String> queryParams(URI url) {
        var params = new HashMap<String, String>();
        String query = url.getRawQuery();
        if (query != null) {
            for (String pair : query.split("&")) {
                String[] entry = pair.split("=", 2);
                if (entry.length == 2) {
                    params.put(entry[0], URLDecoder.decode(entry[1], StandardCharsets.UTF_8));
                }
            }
        }
        return params;
    }

    private static String encode(String text) {
        return URLEncoder.encode(text, StandardCharsets.UTF_8);
    }

    private static String contact() {
        String value = System.getenv("WIKIPEDIA_CONTACT");
        return value == null || value.isBlank() ? "https://github.com/Squizly/nlp-course" : value.strip();
    }
}
