package lab;

import com.fasterxml.jackson.databind.JsonNode;
import org.jsoup.Jsoup;
import org.jsoup.nodes.Element;

import java.io.IOException;
import java.net.URI;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.regex.MatchResult;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

final class WikipediaTools {
    static final int REQUEST_LIMIT = 80;
    static final int LINK_LIMIT = 3;
    private static final int EXCERPT_LIMIT = 7_000;
    private static final Duration REQUEST_SPACING = Duration.ofMillis(550);
    private static final Duration MAX_RETRY_WAIT = Duration.ofSeconds(8);
    private static final Pattern URL = Pattern.compile("(?i)(?:https?://|www\\.)[^\\s<>\"«»]+");
    private static final Pattern EDITION = Pattern.compile("[a-z][a-z0-9-]*");
    private static final Set<String> STOP_WORDS = Set.of("linux", "windows", "microsoft",
            "support", "supports", "поддержка", "поддерживает", "система", "функция", "the", "and", "for");

    private final HttpClient client = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(5))
            .followRedirects(HttpClient.Redirect.NEVER)
            .build();
    private Instant nextRequest = Instant.EPOCH;

    record PageRef(String host, String title, String fragment) {}
    record Article(String title, String url, String excerpt, String note) {}
    record Material(String id, Article article) {}
    record Research(List<Material> materials, List<String> notes, int failures, Set<PageRef> attempted) {
        static final Research EMPTY = new Research(List.of(), List.of(), 0, Set.of());
    }
    private record SearchHit(PageRef page, int relevance) {}
    private record Passage(int order, String text, int relevance) {}

    static final class Budget {
        private int used;

        int used() {
            return used;
        }

        void spend() throws IOException {
            if (used >= REQUEST_LIMIT) {
                throw new IOException("Исчерпан бюджет запросов к Википедии");
            }
            used++;
        }
    }

    static List<PageRef> links(String message) {
        return URL.matcher(message).results().map(MatchResult::group)
                .map(WikipediaTools::trimUrl)
                .map(WikipediaTools::articleLink)
                .flatMap(Optional::stream)
                .distinct()
                .limit(LINK_LIMIT + 1L)
                .toList();
    }

    static String withoutUrls(String text) {
        return URL.matcher(text).replaceAll("").strip();
    }

    private static String trimUrl(String token) {
        String url = token.replaceFirst("[.,;:!?…]+$", "");
        for (String pair : List.of("()", "[]", "{}")) {
            int open = pair.charAt(0);
            int close = pair.charAt(1);
            while (url.endsWith(pair.substring(1))
                    && url.chars().filter(c -> c == close).count() > url.chars().filter(c -> c == open).count()) {
                url = url.substring(0, url.length() - 1);
            }
        }
        return url;
    }

    private static Optional<PageRef> articleLink(String url) {
        try {
            URI uri = URI.create(url);
            if (!isWikipedia(uri)) {
                return Optional.empty();
            }
            String host = uri.getHost().toLowerCase(Locale.ROOT);
            String prefix = host.equals("wikipedia.org") ? "" : host.substring(0, host.length() - 14);
            if (prefix.endsWith(".m")) {
                prefix = prefix.substring(0, prefix.length() - 2);
            }
            if (prefix.isEmpty() || prefix.equals("www") || prefix.equals("m")) {
                prefix = "en";
            }
            if (!EDITION.matcher(prefix).matches()) {
                return Optional.empty();
            }
            String path = uri.getPath();
            String title = path.startsWith("/wiki/") ? path.substring(6) : "";
            if (path.equals("/w/index.php") && uri.getRawQuery() != null) {
                title = Stream.of(uri.getRawQuery().split("&"))
                        .filter(parameter -> parameter.startsWith("title="))
                        .map(parameter -> URLDecoder.decode(parameter.substring(6), StandardCharsets.UTF_8))
                        .findFirst().orElse("");
            }
            return Optional.of(new PageRef(prefix + ".wikipedia.org", title.replace('_', ' ').strip(),
                    uri.getFragment()));
        } catch (IllegalArgumentException e) {
            return Optional.empty();
        }
    }

    private static boolean isWikipedia(URI uri) {
        if (!"https".equalsIgnoreCase(uri.getScheme()) && !"http".equalsIgnoreCase(uri.getScheme())) {
            return false;
        }
        String host = uri.getHost();
        int standardPort = "https".equalsIgnoreCase(uri.getScheme()) ? 443 : 80;
        if (host == null || uri.getRawUserInfo() != null || (uri.getPort() != -1 && uri.getPort() != standardPort)) {
            return false;
        }
        host = host.toLowerCase(Locale.ROOT);
        return host.equals("wikipedia.org") || host.endsWith(".wikipedia.org");
    }

    private List<SearchHit> searchWikipedia(Agents.Query query, Budget budget) throws IOException, InterruptedException {
        String host = switch (query.language()) {
            case "en" -> "en.wikipedia.org";
            case "ru" -> "ru.wikipedia.org";
            default -> throw new IllegalArgumentException("Для поиска доступны разделы en и ru");
        };
        JsonNode results = request(host, Map.of("action", "query", "list", "search",
                "srsearch", query.text(), "srnamespace", "0", "srlimit", "8",
                "srprop", "snippet|redirecttitle|sectiontitle|sectionsnippet"), budget)
                .path("query").path("search");
        if (!results.isArray()) {
            throw new IOException("Ответ MediaWiki не содержит результатов поиска");
        }
        List<String> terms = searchTerms(query.text());
        List<SearchHit> pages = new ArrayList<>();
        for (JsonNode hit : results) {
            String title = hit.path("title").asText();
            if (!title.isBlank()) {
                String headings = (title + " " + hit.path("redirecttitle").asText()
                        + " " + hit.path("sectiontitle").asText()).toLowerCase(Locale.ROOT);
                String snippet = Jsoup.parseBodyFragment(hit.path("snippet").asText()
                        + " " + hit.path("sectionsnippet").asText()).text().toLowerCase(Locale.ROOT);
                int relevance = 12 - pages.size();
                for (String term : terms) {
                    if (headings.contains(term)) {
                        relevance += 5;
                    } else if (snippet.contains(term)) {
                        relevance += 2;
                    }
                }
                pages.add(new SearchHit(new PageRef(host, title, null), relevance));
            }
        }
        return pages;
    }

    Optional<Article> readWikipediaPage(PageRef ref, String focus, Budget budget)
            throws IOException, InterruptedException {
        if (ref.title().isBlank()) {
            return Optional.empty();
        }
        JsonNode query = request(ref.host(), Map.of("action", "query", "prop", "info", "inprop", "url",
                "redirects", "1", "titles", ref.title()), budget).path("query");
        JsonNode page = query.path("pages").path(0);
        if (page.path("missing").asBoolean() || page.path("invalid").asBoolean()) {
            return Optional.empty();
        }
        long pageId = page.path("pageid").asLong();
        if (pageId <= 0) {
            throw new IOException("Ответ MediaWiki не содержит идентификатор статьи");
        }
        if (page.path("ns").asInt(-1) != 0) {
            return Optional.empty();
        }
        String url = page.path("fullurl").asText();
        if (articleLink(url).isEmpty()) {
            throw new IOException("MediaWiki не вернула корректный адрес статьи");
        }
        JsonNode parsed = request(ref.host(), Map.of("action", "parse", "pageid", Long.toString(pageId),
                "prop", "text", "disableeditsection", "1", "disabletoc", "1"), budget).path("parse");
        if (!parsed.path("text").isTextual()) {
            throw new IOException("Ответ MediaWiki не содержит текста статьи");
        }
        Element article = Jsoup.parseBodyFragment(parsed.path("text").asText()).body();
        article.select(".reference, .mw-editsection, .reflist, .navbox, .sidebar, .metadata, style, script").remove();
        List<Element> blocks = article.select("h2, h3, h4, h5, h6, p, li, dd, tr");
        String fragment = ref.fragment();
        if (fragment == null || fragment.isBlank()) {
            for (JsonNode redirect : query.path("redirects")) {
                if (redirect.hasNonNull("tofragment")) {
                    fragment = redirect.path("tofragment").asText();
                }
            }
        }
        String note = "";
        if (fragment != null && !fragment.isBlank()) {
            Optional<List<Element>> section = section(blocks, fragment);
            if (section.isPresent()) {
                blocks = section.get();
                note = "Проверен указанный раздел статьи.";
            } else {
                note = "Указанный якорь не найден, проверена статья целиком.";
            }
        }
        return Optional.of(new Article(page.path("title").asText(ref.title()), url,
                selectPassages(blocks, focus), note));
    }

    private static Optional<List<Element>> section(List<Element> blocks, String fragment) {
        String anchor = fragment.replace(' ', '_');
        for (int i = 0; i < blocks.size(); i++) {
            Element heading = blocks.get(i);
            int level = headingLevel(heading);
            if (level > 6) {
                continue;
            }
            boolean matches = heading.id().equals(anchor) || heading.text().replace(' ', '_').equals(anchor)
                    || heading.select("[id]").stream().anyMatch(element -> element.id().equals(anchor));
            if (matches) {
                int end = i + 1;
                while (end < blocks.size() && headingLevel(blocks.get(end)) > level) {
                    end++;
                }
                return Optional.of(blocks.subList(i, end));
            }
        }
        return Optional.empty();
    }

    private static int headingLevel(Element element) {
        String tag = element.normalName();
        return tag.length() == 2 && tag.charAt(0) == 'h' ? tag.charAt(1) - '0' : 7;
    }

    private static List<String> searchTerms(String focus) {
        return Pattern.compile("[\\p{L}\\p{N}]+").matcher(focus.toLowerCase(Locale.ROOT)).results()
                .map(MatchResult::group)
                .filter(term -> term.length() >= 3 && !STOP_WORDS.contains(term)).distinct().limit(40).toList();
    }

    private static String selectPassages(List<Element> blocks, String focus) {
        List<String> terms = searchTerms(focus);
        List<Passage> passages = new ArrayList<>();
        String heading = "";
        for (Element block : blocks) {
            if (headingLevel(block) <= 6) {
                heading = block.text();
                continue;
            }
            String text = block.text();
            if (text.isBlank()) {
                continue;
            }
            String lower = text.toLowerCase(Locale.ROOT);
            String section = heading.toLowerCase(Locale.ROOT);
            int relevance = 0;
            for (String term : terms) {
                if (lower.contains(term)) {
                    relevance += 2;
                }
                if (section.contains(term)) {
                    relevance++;
                }
            }
            String passage = heading.isBlank() ? text : heading + "\n" + text;
            passages.add(new Passage(passages.size(), Pipeline.clip(passage, 1_600), relevance));
        }
        List<Passage> ranked = passages.stream().sorted(Comparator
                .comparingInt((Passage passage) -> passage.order() < 2 ? Integer.MAX_VALUE : passage.relevance())
                .reversed()).toList();
        List<Passage> selected = new ArrayList<>();
        int remaining = EXCERPT_LIMIT;
        for (Passage passage : ranked) {
            if (passage.text().length() + 2 <= remaining) {
                selected.add(passage);
                remaining -= passage.text().length() + 2;
            }
        }
        return selected.stream().sorted(Comparator.comparingInt(Passage::order)).map(Passage::text)
                .collect(Collectors.joining("\n\n"));
    }

    Research gather(List<PageRef> links, List<Agents.Query> queries, String focus, String prefix,
                    int articleLimit, Research previous, Budget budget) throws InterruptedException {
        LinkedHashSet<PageRef> candidates = new LinkedHashSet<>(links);
        List<String> notes = new ArrayList<>(previous.notes());
        int failures = previous.failures();
        Set<PageRef> attempted = new LinkedHashSet<>(previous.attempted());
        if (links.isEmpty()) {
            Map<PageRef, Integer> relevance = new LinkedHashMap<>();
            for (Agents.Query query : queries) {
                try {
                    List<SearchHit> available = searchWikipedia(query, budget).stream()
                            .filter(hit -> !attempted.contains(hit.page())).toList();
                    // Даем каждому направлению поиска шанс, затем дополняем общим рейтингом.
                    if (candidates.size() < articleLimit - attempted.size() - 2) {
                        available.stream().filter(hit -> !candidates.contains(hit.page()))
                                .max(Comparator.comparingInt(SearchHit::relevance))
                                .ifPresent(hit -> candidates.add(hit.page()));
                    }
                    for (SearchHit hit : available) {
                        relevance.merge(hit.page(), hit.relevance(), (first, next) -> Math.max(first, next) + 2);
                    }
                } catch (IOException e) {
                    failures++;
                    notes.add(e.getMessage());
                }
            }
            relevance.entrySet().stream().sorted(Map.Entry.<PageRef, Integer>comparingByValue().reversed())
                    .map(Map.Entry::getKey).forEach(candidates::add);
        }
        List<Material> materials = new ArrayList<>(previous.materials());
        Set<String> seen = new LinkedHashSet<>();
        for (Material material : materials) {
            seen.add(material.article().url() + "\n" + material.article().excerpt());
        }
        for (PageRef ref : candidates) {
            if (attempted.size() >= articleLimit) {
                break;
            }
            if (!attempted.add(ref)) {
                continue;
            }
            try {
                Optional<Article> found = readWikipediaPage(ref, focus, budget);
                if (found.isEmpty()) {
                    notes.add("Страница «" + Pipeline.clip(ref.title(), 150) + "» отсутствует или ссылка не ведёт на статью.");
                    continue;
                }
                Article article = found.get();
                if (seen.add(article.url() + "\n" + article.excerpt())) {
                    materials.add(new Material(prefix + (materials.size() + 1), article));
                }
            } catch (IOException e) {
                failures++;
                notes.add(e.getMessage());
            }
        }
        if (links.size() > LINK_LIMIT) {
            notes.add("Проверены первые три ссылки.");
        }
        return new Research(List.copyOf(materials), List.copyOf(notes), failures, Set.copyOf(attempted));
    }

    private JsonNode request(String host, Map<String, String> parameters, Budget budget)
            throws IOException, InterruptedException {
        String query = parameters.entrySet().stream()
                .map(entry -> entry.getKey() + "=" + URLEncoder.encode(entry.getValue(), StandardCharsets.UTF_8))
                .collect(Collectors.joining("&"));
        HttpRequest request = HttpRequest.newBuilder(URI.create("https://" + host
                        + "/w/api.php?format=json&formatversion=2&maxlag=5&" + query))
                .header("User-Agent", "LinuxDebateLab/1.0 (https://github.com/Squizly/nlp-course) Java/21")
                .header("Accept", "application/json")
                .timeout(Duration.ofSeconds(10)).build();
        IOException failure = new IOException("Википедия не ответила");
        for (int attempt = 0; attempt < 2; attempt++) {
            Duration wait = Duration.between(Instant.now(), nextRequest);
            if (wait.compareTo(MAX_RETRY_WAIT) > 0) {
                throw new IOException("Википедия попросила отложить запросы из-за нагрузки");
            }
            if (wait.isPositive()) {
                Thread.sleep(wait);
            }
            budget.spend();
            nextRequest = Instant.now().plus(REQUEST_SPACING);
            HttpResponse<String> response;
            try {
                response = client.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            } catch (IOException e) {
                failure = new IOException("Не удалось связаться с Википедией (" + host + ")");
                continue;
            }
            int status = response.statusCode();
            if (status != 200) {
                failure = new IOException("Википедия вернула HTTP " + status + " (" + host + ")");
                if (status == 429 || status == 503) {
                    pauseRequests(response);
                }
                if (status == 429 || status >= 500) {
                    continue;
                }
                throw failure;
            }
            JsonNode data = Agents.JSON.readTree(response.body());
            String error = data.path("error").path("code").asText();
            if (error.isBlank() && data.isObject()) {
                return data;
            }
            failure = new IOException("Википедия не обработала запрос (" + host + ")");
            if (!Set.of("maxlag", "ratelimited", "readonly").contains(error)) {
                throw failure;
            }
            pauseRequests(response);
        }
        throw failure;
    }

    private void pauseRequests(HttpResponse<?> response) {
        String header = response.headers().firstValue("Retry-After").orElse("5");
        Instant now = Instant.now();
        Instant resume;
        try {
            resume = now.plusSeconds(Long.parseLong(header));
        } catch (NumberFormatException e) {
            try {
                resume = ZonedDateTime.parse(header, DateTimeFormatter.RFC_1123_DATE_TIME).toInstant();
            } catch (DateTimeParseException invalidDate) {
                resume = now.plusSeconds(5);
            }
        }
        if (resume.isAfter(nextRequest)) {
            nextRequest = resume;
        }
    }
}
