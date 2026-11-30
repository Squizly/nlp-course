import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;

import java.net.URI;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.StringJoiner;

final class Debate {
    private static final String DEFAULT_OPENING = "Объявляю заседание по делу о превосходстве Linux открытым.";

    private final DebateAgents agents;
    private final Wikipedia wikipedia;
    private final MessageWindowChatMemory memory = MessageWindowChatMemory.withMaxMessages(8);

    Debate(DebateAgents agents, Wikipedia wikipedia) {
        this.agents = agents;
        this.wikipedia = wikipedia;
    }

    String reply(String input) {
        List<URI> links = Wikipedia.linksIn(input);
        String message = Wikipedia.withoutLinks(input);
        if (!links.isEmpty()) {
            message = (message + " [Приложены ссылки на Википедию.]").strip();
        }
        var plan = extractPlan(message);
        if (plan.claims().isEmpty()) {
            return "Сформулируйте проверяемое утверждение о Linux. Одних фанфар для спора об ОС мало.";
        }

        var turn = wikipedia.startTurn();
        var findings = new ArrayList<Finding>();
        for (DebateAgents.Claim claim : plan.claims()) {
            findings.add(investigate(turn, claim, links));
        }

        boolean turnLimitReached = plan.moreClaims() || links.size() > Wikipedia.MAX_LINKS;
        String answer = renderReply(findings, turnLimitReached);
        remember(message, findings);
        return answer;
    }

    private DebateAgents.Plan extractPlan(String message) {
        var plan = agents.extractClaims(message, List.of());
        if (plan.claims().isEmpty() && !memory.messages().isEmpty()) {
            return agents.extractClaims(message, history());
        }
        return plan;
    }

    private String renderReply(List<Finding> findings, boolean turnLimitReached) {
        var excerpts = new LinkedHashSet<String>();
        for (Finding finding : findings) {
            if (finding.linux().decision() == DebateAgents.Decision.SUPPORTED) {
                excerpts.add(finding.linux().evidence().excerpt());
            }
            if (finding.windows() != null) {
                excerpts.add(finding.windows().excerpt());
            }
        }

        Map<String, String> translations = agents.translateEvidence(List.copyOf(excerpts));
        var speech = prepareSpeech(findings);
        var answer = new StringJoiner("\n\n");
        answer.add(speech.opening().isBlank() ? DEFAULT_OPENING : speech.opening());
        boolean manyClaims = findings.size() > 1;
        int nextTradeoff = 0;
        for (Finding finding : findings) {
            String tradeoff = "";
            if (finding.status() == Status.WINDOWS_NOT_FOUND && nextTradeoff < speech.tradeoffs().size()) {
                tradeoff = speech.tradeoffs().get(nextTradeoff++);
            }
            answer.add(finding.render(tradeoff, manyClaims, translations));
        }
        if (turnLimitReached) {
            answer.add("За ход проверяю до трёх тезисов и трёх ссылок Википедии. Остальное можно прислать следующей репликой.");
        }
        return answer.toString();
    }

    private DebateAgents.Speech prepareSpeech(List<Finding> findings) {
        var topics = findings.stream().map(finding -> finding.claim().text()).toList();
        var withoutComparison = findings.stream()
                .filter(finding -> finding.status() == Status.WINDOWS_NOT_FOUND)
                .map(finding -> finding.claim().text())
                .toList();
        try {
            return agents.argue(topics, withoutComparison);
        } catch (RuntimeException e) {
            // При сбое оформления показываем уже проверенные факты.
            return new DebateAgents.Speech(DEFAULT_OPENING, List.of());
        }
    }

    private void remember(String message, List<Finding> findings) {
        // В память сохраняем реплику и краткие итоги. Статьи остаются в пределах текущего хода.
        var summary = new StringJoiner("; ");
        for (Finding finding : findings) {
            summary.add(finding.claim().text() + " — " + finding.status().remark);
        }
        memory.add(UserMessage.from(DebateAgents.limit(message, 450)));
        memory.add(AiMessage.from(DebateAgents.limit(summary.toString(), 750)));
    }

    private Finding investigate(Wikipedia.Turn turn, DebateAgents.Claim claim, List<URI> links) {
        boolean linked = !links.isEmpty();
        String linuxTerms = claim.linuxQuery() + " " + claim.text();
        String linuxQuery = claim.linuxQuery().toLowerCase(Locale.ROOT).contains("linux")
                ? claim.linuxQuery() : "Linux " + claim.linuxQuery();
        var linux = linked
                ? turn.readLinks(links, linuxTerms, "Linux")
                : turn.search(linuxQuery, linuxTerms, "Linux");
        DebateAgents.Verification verification = agents.verifyLinux(claim, linux.sources());
        if (verification.decision() != DebateAgents.Decision.SUPPORTED) {
            Status status = linked ? Status.LINK_UNCONFIRMED : Status.SEARCH_UNCONFIRMED;
            if (verification.decision() != DebateAgents.Decision.REFUTED && !linux.problem().isBlank()) {
                status = Status.LINUX_UNAVAILABLE;
            }
            return new Finding(claim, status, verification, null, linux.problem());
        }

        String windowsTerms = claim.windowsQuery() + " " + linuxTerms;
        var windows = searchWindows(turn, claim.windowsQuery(), windowsTerms);
        var candidates = new ArrayList<>(windows.sources());
        if (linked) {
            // В статье пользователя тоже может быть отдельный раздел о Windows.
            String verifiedUrl = verification.evidence().source().url();
            for (Wikipedia.Source source : turn.readLinks(links, windowsTerms, "Windows").sources()) {
                if (source.url().equals(verifiedUrl)) {
                    candidates.removeIf(candidate -> candidate.url().equals(verifiedUrl));
                    candidates.add(0, source);
                    break;
                }
            }
        }
        DebateAgents.Evidence comparison = agents.compareWindows(claim, verification.evidence(), candidates);
        if (comparison != null) {
            return new Finding(claim, Status.WINDOWS_FOUND, verification, comparison, windows.problem());
        }
        Status status = windows.problem().isBlank() ? Status.WINDOWS_NOT_FOUND : Status.WINDOWS_UNAVAILABLE;
        return new Finding(claim, status, verification, comparison, windows.problem());
    }

    private Wikipedia.Research searchWindows(Wikipedia.Turn turn, String query, String terms) {
        String phrase = query.replace('"', ' ').strip();
        if (phrase.contains(" ")) {
            var precise = turn.search("Windows \"" + phrase + "\"", terms, "Windows");
            if (!precise.sources().isEmpty() || !precise.problem().isBlank()) {
                return precise;
            }
        }
        return turn.search("Microsoft Windows " + query, terms, "Windows");
    }

    private List<Map<String, String>> history() {
        var history = new ArrayList<Map<String, String>>();
        for (var message : memory.messages()) {
            if (message instanceof UserMessage user) {
                history.add(Map.of("role", "user", "text", user.singleText()));
            } else if (message instanceof AiMessage assistant) {
                history.add(Map.of("role", "assistant", "text", assistant.text()));
            }
        }
        return history;
    }

    private enum Status {
        LINK_UNCONFIRMED("В присланных статьях подтверждения нет. Перечитай собственные пруфлинки."),
        SEARCH_UNCONFIRMED("Поиск по Википедии не подтвердил тезис. Похоже, Windows ты видел лишь на чужих скриншотах. "
                + "Запусти её хоть раз, прежде чем вручать Linux кубок."),
        WINDOWS_FOUND("Открывай статьи и возвращайся, когда научишься читать Википедию до конца."),
        WINDOWS_NOT_FOUND("Подтверждённого аналога в Windows в найденных статьях нет."),
        LINUX_UNAVAILABLE("Проверку Linux завершить не удалось."),
        WINDOWS_UNAVAILABLE("Подтверждение для Linux есть. Поиск аналога в Windows завершить не удалось.");

        final String remark;

        Status(String remark) {
            this.remark = remark;
        }
    }

    private record Finding(DebateAgents.Claim claim, Status status, DebateAgents.Verification linux,
                           DebateAgents.Evidence windows, String problem) {
        String render(String tradeoff, boolean manyClaims, Map<String, String> translations) {
            var paragraph = new StringJoiner("\n");
            if (manyClaims) {
                paragraph.add("«" + claim.text() + "»");
            }
            if (linux.decision() == DebateAgents.Decision.SUPPORTED) {
                addExcerpt(paragraph, "Что подтверждает статья о Linux", linux.evidence(), translations);
            }
            if (windows != null) {
                addExcerpt(paragraph, "В Windows есть способ решить сопоставимую задачу", windows, translations);
            }
            paragraph.add(status.remark);
            if (status == Status.WINDOWS_NOT_FOUND) {
                paragraph.add(tradeoff.isBlank() ? """
                        У Linux и Windows разные проектные приоритеты и разные сценарии использования. \
                        Сначала решите, нужна ли эта возможность под вашу задачу. \
                        Иначе одна удачная функция превращается в чемпионский кубок по дисциплине, которую вы сами выбрали.\
                        """ : tradeoff);
            }
            if (!problem.isBlank()) {
                paragraph.add("Ограничение проверки: " + problem + ".");
            }
            var cited = new HashSet<String>();
            cite(paragraph, linux.evidence(), cited);
            cite(paragraph, windows, cited);
            return paragraph.toString();
        }

        private static void addExcerpt(StringJoiner paragraph, String label, DebateAgents.Evidence evidence,
                                       Map<String, String> translations) {
            String original = evidence.excerpt();
            String translated = translations.get(original);
            if (translated == null) {
                paragraph.add(label + "\nПеревод выдержки недоступен. Оригинал есть в статье по ссылке ниже.");
            } else {
                String heading = translated.equals(original) ? label : label + " (перевод)";
                paragraph.add(heading + "\n«" + translated + "»");
            }
        }

        private static void cite(StringJoiner paragraph, DebateAgents.Evidence evidence, Set<String> cited) {
            if (evidence != null && cited.add(evidence.source().url())) {
                paragraph.add("• " + evidence.source().title() + " — " + evidence.source().url());
            }
        }
    }
}
