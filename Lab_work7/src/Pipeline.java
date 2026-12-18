package lab;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Consumer;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

final class Pipeline {
    enum Branch { A, B, C, D, TECHNICAL }
    enum Status { CONFIRMED, REFUTED, UNCONFIRMED, COMPARABLE, NONE, TECHNICAL }
    enum Origin { USER_LINK, FACT_SEARCH, WINDOWS_SEARCH, ARCHIVE }
    enum Verification { SUBMITTED_LINKS, SEARCH, ARCHIVE }

    record Evidence(String title, String url, String quote, Origin origin) {}
    record Finding(Status status, String reason, List<Evidence> evidence) {}
    record Decision(String thesis, Branch branch, Verification mode, Finding linux, Finding windows,
                    List<Evidence> documents) {
        List<Evidence> evidence() {
            return Stream.of(linux.evidence(), windows == null ? List.<Evidence>of() : windows.evidence(), documents)
                    .flatMap(List::stream).distinct().toList();
        }
    }

    record Round(String text, boolean hasClaim, Map<String, Evidence> sources) {}
    private record Work(int id, Agents.Claim claim, Decision reused) {}
    private record Topic(int number, String thesis, String feature) {}
    private record TextSource(String id, String title, String text, String note) {}
    private record Exhibit(String id, String title, String quote, Origin origin) {}
    private record CourtRecord(String thesis, Branch branch, Verification mode, Status linuxStatus, String linuxReason,
                               Status windowsStatus, String windowsReason, List<Exhibit> exhibits) {}

    private static final int CLAIM_LIMIT = 2;
    private static final int LINUX_FIRST = 4;
    private static final int LINUX_LIMIT = 8;
    private static final int WINDOWS_FIRST = 5;
    private static final int WINDOWS_LIMIT = 15;
    private static final Pattern REFERENCE = Pattern.compile("\\[([LW]?\\d+)\\]");
    private static final Pattern SOURCE_BLAME = Pattern.compile(
            "(?iu)пруфлинк|(?:сво\\p{L}*|ваш\\p{L}*)\\s+(?:пруф|ссылк|улик|экспонат)"
                    + "|(?:улик|ссылк|экспонат)\\p{L}*\\s+свидетел");
    private static final Pattern FALSE_SUBMISSION = Pattern.compile(
            "(?iu)предъявленн\\p{L}*\\s+(?:стать|материал|ссылк|источник|доказательств)"
                    + "|собственн\\p{L}*\\s+доказательств|(?:стать|ссылк|источник)\\p{L}*\\s+пользовател"
                    + "|свидетел\\p{L}*\\s+(?:предъявил|принёс|приложил|прислал)");
    private static final Pattern META = Pattern.compile(
            "(?iu)условный сценарий|не добавляя новых технических|за пределами представленных материалов"
                    + "|защита в этом исходе|(?-i:\\b(?:UNCONFIRMED|CONFIRMED|REFUTED|COMPARABLE|NONE|TECHNICAL)\\b)");
    private static final Pattern FOLLOW_UP = Pattern.compile(
            "(?iu)(?:предыдущ\\p{L}*|прошл\\p{L}*)\\s+(?:аргумент|довод|тезис)|только что признал");
    private static final Set<Status> LINUX_STATUSES = Set.of(Status.CONFIRMED, Status.REFUTED, Status.UNCONFIRMED);
    private static final Set<Status> WINDOWS_STATUSES = Set.of(Status.COMPARABLE, Status.NONE);

    private final Agents agents;
    private final WikipediaTools wikipedia;
    private final DebateMemory memory;

    Pipeline(Agents agents, WikipediaTools wikipedia, DebateMemory memory) {
        this.agents = agents;
        this.wikipedia = wikipedia;
        this.memory = memory;
    }

    Round hear(String line, Consumer<String> debug) throws InterruptedException {
        String message = clip(withoutControls(WikipediaTools.withoutUrls(line)), 2_500);
        List<WikipediaTools.PageRef> links = WikipediaTools.links(line);
        String history = memory.history();
        WikipediaTools.Budget budget = new WikipediaTools.Budget();
        Round result;
        try {
            result = deliberate(message, links, history, budget, debug);
        } catch (RuntimeException e) {
            debug.accept("[Пайплайн] Сбой обработки: " + errorDetails(e));
            result = new Round("Суд откладывает слушание. " + errorDetails(e), false, Map.of());
        }
        debug.accept("[Лимит] MediaWiki: " + budget.used() + "/" + WikipediaTools.REQUEST_LIMIT);
        memory.remember(message, result.text());
        return result;
    }

    private Round deliberate(String message, List<WikipediaTools.PageRef> links, String history,
                             WikipediaTools.Budget budget, Consumer<String> debug) throws InterruptedException {
        Agents.Extraction extracted = Agents.parse(agents.extractor().extract(Agents.json(message), history),
                Agents.Extraction.class);
        if (extracted == null || extracted.claims() == null) {
            throw new IllegalStateException("Нет списка тезисов");
        }
        List<Agents.Claim> claims = extracted.claims().stream().filter(Objects::nonNull)
                .filter(claim -> !clean(claim.thesis(), 500).isBlank()).limit(CLAIM_LIMIT).toList();
        if (claims.isEmpty() && FOLLOW_UP.matcher(message).find()) {
            DebateMemory.Case previous = memory.latestSingleClaim();
            if (previous != null) {
                String thesis = previous.decision().thesis();
                claims = List.of(new Agents.Claim(thesis, thesis, "", "", previous.id(), false));
            }
        }
        debug.accept("[Следователь] Проверяемых тезисов: " + claims.size());
        if (claims.isEmpty()) {
            String clarification = clean(extracted.clarification(), 380);
            return new Round(clarification.isBlank()
                    ? "Свидетель, назовите конкретное проверяемое преимущество Linux." : clarification,
                    false, Map.of());
        }

        List<Work> work = new ArrayList<>();
        for (Agents.Claim extractedClaim : claims) {
            Agents.Claim claim = new Agents.Claim(clean(extractedClaim.thesis(), 500), clean(extractedClaim.feature(), 180),
                    clean(extractedClaim.enQuery(), 160), clean(extractedClaim.ruQuery(), 160),
                    extractedClaim.previousId(), extractedClaim.newArgument());
            DebateMemory.Case previous = memory.previous(claim);
            boolean sameLinks = previous != null && (links.isEmpty() || Set.copyOf(links).equals(Set.copyOf(previous.links())));
            boolean repeat = sameLinks && (!claim.newArgument()
                    || DebateMemory.normalize(message).equals(DebateMemory.normalize(previous.message())));
            work.add(new Work(work.size() + 1, claim, repeat ? previous.decision() : null));
        }

        List<Work> pending = work.stream().filter(item -> item.reused() == null).toList();
        if (pending.size() < work.size()) {
            debug.accept("[Архив] Повторных тезисов: " + (work.size() - pending.size()));
        }
        Map<Integer, Decision> decisions = pending.isEmpty() ? Map.of() : investigate(pending, links, budget, debug);
        List<Decision> ordered = work.stream().map(item -> item.reused() == null ? decisions.get(item.id())
                : item.reused()).toList();

        List<Evidence> documents = ordered.stream().flatMap(decision -> decision.evidence().stream()).toList();
        Map<String, Evidence> sources = new LinkedHashMap<>();
        Map<String, String> ids = new LinkedHashMap<>();
        for (Evidence document : documents) {
            if (!ids.containsKey(document.url())) {
                String id = Integer.toString(ids.size() + 1);
                ids.put(document.url(), id);
                sources.put(id, document);
            }
        }
        String findings = ordered.stream().map(decision -> findings(decision, ids, ordered.size() > 1))
                .collect(Collectors.joining("\n\n"));
        if (ordered.stream().allMatch(decision -> decision.branch() == Branch.TECHNICAL)) {
            return new Round("Суд откладывает слушание.\n\n" + findings,
                    true, sources);
        }
        List<CourtRecord> records = work.stream().map(item -> courtRecord(
                item.reused() == null ? decisions.get(item.id()) : item.reused(), ids, item.reused() != null)).toList();
        debug.accept("[Судья] Ветки: " + ordered.stream().map(Decision::branch).toList());
        List<String> relatedCases = work.stream().map(item -> memory.previous(item.claim()))
                .filter(Objects::nonNull).distinct().map(entry -> "Дело №" + entry.id() + ": " + entry.decision().thesis())
                .toList();
        Agents.Ruling ruling = Agents.parse(agents.judge().rule(Agents.json(message), Agents.json(records),
                        Agents.json(relatedCases)),
                Agents.Ruling.class);
        if (ruling == null || ruling.paragraphs() == null
                || ruling.paragraphs().stream().allMatch(part -> clean(part, 1_000).isBlank())) {
            throw new IllegalStateException("Судья вернул пустое решение");
        }
        List<List<String>> requiredReferences = ordered.stream().flatMap(decision -> Stream.of(
                        decision.linux().evidence().isEmpty() ? decision.documents() : decision.linux().evidence(),
                        decision.windows() == null ? List.<Evidence>of() : decision.windows().evidence()))
                .filter(evidence -> !evidence.isEmpty())
                .map(evidence -> evidence.stream().map(source -> ids.get(source.url())).distinct().toList())
                .toList();
        String answer = render(ruling, sources.keySet(), requiredReferences, findings, records);

        score(pending.stream().map(item -> decisions.get(item.id())).toList());
        for (Work item : pending) {
            Decision decision = decisions.get(item.id());
            if (decision.branch() != Branch.TECHNICAL) {
                memory.file(decision, message, links);
            }
        }
        return new Round(answer, true, sources);
    }

    private Map<Integer, Decision> investigate(List<Work> work, List<WikipediaTools.PageRef> links,
                                              WikipediaTools.Budget budget, Consumer<String> debug)
            throws InterruptedException {
        List<Agents.Query> queries = new ArrayList<>();
        for (Work item : work) {
            queries.add(new Agents.Query("en", item.claim().enQuery()));
        }
        for (Work item : work) {
            queries.add(new Agents.Query("ru", item.claim().ruQuery()));
        }
        boolean submittedLinks = !links.isEmpty();
        Verification mode = submittedLinks ? Verification.SUBMITTED_LINKS : Verification.SEARCH;
        Origin origin = submittedLinks ? Origin.USER_LINK : Origin.FACT_SEARCH;
        queries = submittedLinks ? List.of() : usableQueries(queries, List.of(), LINUX_FIRST);
        if (!submittedLinks && queries.isEmpty()) {
            queries = List.of(new Agents.Query("ru", work.getFirst().claim().thesis()));
        }

        WikipediaTools.Research linux = wikipedia.gather(links, queries, focus(work, queries), "L",
                submittedLinks ? WikipediaTools.LINK_LIMIT : LINUX_FIRST, WikipediaTools.Research.EMPTY, budget);
        debugResearch(debug, submittedLinks ? "Только предъявленные ссылки" : "Поиск MediaWiki", linux);
        String topics = Agents.json(topics(work));
        String stage = submittedLinks ? "Только предъявленные ссылки" : "Первый поиск";
        Agents.Checks checks = Agents.parse(agents.checker().check(topics, stage, researchInput(linux, queries)),
                Agents.Checks.class);
        Map<Integer, Finding> facts = assess(work, checks, LINUX_STATUSES, linux, origin);

        List<Work> unresolved = unresolved(work, facts, Status.UNCONFIRMED);
        List<Agents.Query> followUp = submittedLinks ? List.of() : retryQueries(checks, unresolved, queries, LINUX_LIMIT);
        if (!followUp.isEmpty()) {
            debug.accept("[Эксперт] Уточняющие запросы: " + queryTexts(followUp));
            linux = wikipedia.gather(List.of(), followUp, focus(unresolved, followUp), "L", LINUX_LIMIT, linux, budget);
            debugResearch(debug, "Уточнение проверки тезисов", linux);
            Agents.Checks revised = Agents.parse(agents.checker().check(Agents.json(topics(unresolved)),
                    "Последний этап поиска", researchInput(linux, followUp)), Agents.Checks.class);
            facts.putAll(assess(unresolved, revised, LINUX_STATUSES, linux, origin));
        }
        debug.accept("[Эксперт] " + facts.values().stream().map(finding -> description(finding.status())).toList());

        List<Work> confirmed = work.stream().filter(item -> facts.get(item.id()).status() == Status.CONFIRMED).toList();
        Map<Integer, Finding> windows = confirmed.isEmpty() ? Map.of() : advocate(confirmed, budget, debug);
        List<Evidence> submitted = submittedLinks ? linux.materials().stream()
                .map(material -> evidence(material, "", Origin.USER_LINK)).toList() : List.of();
        Map<Integer, Decision> decisions = new LinkedHashMap<>();
        for (Work item : work) {
            Finding fact = facts.get(item.id());
            Finding counter = windows.get(item.id());
            Branch branch = switch (fact.status()) {
                case CONFIRMED -> switch (counter.status()) {
                    case COMPARABLE -> Branch.C;
                    case NONE -> Branch.D;
                    default -> Branch.TECHNICAL;
                };
                case REFUTED, UNCONFIRMED -> links.isEmpty() ? Branch.A : Branch.B;
                default -> Branch.TECHNICAL;
            };
            decisions.put(item.id(), new Decision(item.claim().thesis(), branch, mode, fact, counter, submitted));
        }
        return decisions;
    }

    private Map<Integer, Finding> advocate(List<Work> confirmed, WikipediaTools.Budget budget, Consumer<String> debug)
            throws InterruptedException {
        Map<Integer, Finding> results = new LinkedHashMap<>();
        try {
            String topics = Agents.json(topics(confirmed));
            debug.accept("[Адвокат] Подготовка запросов по подтверждённым тезисам");
            Agents.SearchPlan plan = Agents.parse(agents.advocate().research("PLAN", topics, memory.archive()),
                    Agents.SearchPlan.class);
            List<Agents.Query> queries = usableQueries(plan == null ? null : plan.queries(), List.of(), WINDOWS_FIRST);
            if (queries.isEmpty()) {
                throw new IllegalStateException("Адвокат не подготовил запросы");
            }
            debug.accept("[Адвокат] Поисковые запросы: " + queryTexts(queries));
            WikipediaTools.Research research = wikipedia.gather(List.of(), queries, focus(confirmed, queries), "W",
                    WINDOWS_FIRST, WikipediaTools.Research.EMPTY, budget);
            debugResearch(debug, "Поиск доводов о Windows", research);
            Agents.Checks checks = Agents.parse(agents.advocate().research("ASSESS", topics, researchInput(research, queries)),
                    Agents.Checks.class);
            results.putAll(assess(confirmed, checks, WINDOWS_STATUSES, research, Origin.WINDOWS_SEARCH));

            List<Work> unresolved = unresolved(confirmed, results, Status.NONE);
            List<Agents.Query> followUp = retryQueries(checks, unresolved, queries, WINDOWS_LIMIT);
            if (!followUp.isEmpty()) {
                debug.accept("[Адвокат] Уточняющие запросы: " + queryTexts(followUp));
                research = wikipedia.gather(List.of(), followUp, focus(unresolved, followUp), "W",
                        WINDOWS_LIMIT, research, budget);
                debugResearch(debug, "Уточнение доводов о Windows", research);
                Agents.Checks revised = Agents.parse(agents.advocate().research("FINAL", Agents.json(topics(unresolved)),
                        researchInput(research, followUp)), Agents.Checks.class);
                results.putAll(assess(unresolved, revised, WINDOWS_STATUSES, research, Origin.WINDOWS_SEARCH));
            }
            debug.accept("[Адвокат] " + results.values().stream().map(finding -> description(finding.status())).toList());
        } catch (RuntimeException e) {
            debug.accept("[Адвокат] " + errorDetails(e));
            for (Work item : confirmed) {
                results.put(item.id(), technical(errorDetails(e)));
            }
        }
        return results;
    }

    private static Map<Integer, Finding> assess(List<Work> work, Agents.Checks checks, Set<Status> statuses,
                                               WikipediaTools.Research research, Origin origin) {
        Map<Integer, Finding> findings = new LinkedHashMap<>();
        for (Work item : work) {
            findings.put(item.id(), interpret(checks, item.id(), statuses, research, origin));
        }
        return findings;
    }

    private static List<Work> unresolved(List<Work> work, Map<Integer, Finding> findings, Status status) {
        return work.stream().filter(item -> findings.get(item.id()).status() == status).toList();
    }

    private static List<Agents.Query> retryQueries(Agents.Checks checks, List<Work> unresolved,
                                                  List<Agents.Query> used, int totalLimit) {
        if (unresolved.isEmpty() || checks == null || checks.checks() == null) {
            return List.of();
        }
        List<Agents.Query> suggested = checks.checks().stream().filter(Objects::nonNull)
                .filter(check -> check.retryQueries() != null
                        && unresolved.stream().anyMatch(item -> item.id() == check.claim()))
                .flatMap(check -> check.retryQueries().stream()).toList();
        return usableQueries(suggested, used, totalLimit - used.size());
    }

    private static Finding interpret(Agents.Checks checks, int id, Set<Status> allowed,
                                     WikipediaTools.Research research, Origin origin) {
        List<Agents.Check> matching = checks == null || checks.checks() == null ? List.of()
                : checks.checks().stream().filter(Objects::nonNull).filter(check -> check.claim() == id).toList();
        if (matching.size() != 1) {
            return technical("Агент не вынес однозначного заключения по тезису.");
        }
        Agents.Check check = matching.getFirst();
        Status status = Arrays.stream(Status.values()).filter(value -> value.name().equals(check.status()))
                .findFirst().orElse(Status.TECHNICAL);
        String reason = REFERENCE.matcher(clean(check.reason(), 650)).replaceAll("").strip();
        if (!allowed.contains(status) || reason.isBlank()) {
            return technical("Ответ агента не прошёл проверку формата.");
        }
        List<Agents.Citation> citations = check.citations() == null ? List.of() : check.citations();
        List<Evidence> verified = citations.stream().filter(Objects::nonNull).limit(2)
                .map(citation -> verifyCitation(citation, research.materials(), origin))
                .filter(Objects::nonNull).toList();
        boolean decisive = status == Status.CONFIRMED || status == Status.REFUTED || status == Status.COMPARABLE;
        if (decisive && verified.isEmpty()) {
            return technical("Агент не предъявил проверяемую дословную цитату из полученных материалов.");
        }
        if (!decisive && research.failures() > 0) {
            return technical("Википедия не вернула часть запрошенных материалов. "
                    + clip(String.join(" ", research.notes()), 400));
        }
        if (status == Status.NONE) {
            return new Finding(status, "В найденных статьях не подтверждён аналог для Windows.",
                    List.of());
        }
        if (!research.notes().isEmpty() && status == Status.UNCONFIRMED) {
            reason += " " + clip(String.join(" ", research.notes()), 400);
        }
        return new Finding(status, reason, verified);
    }

    private static Evidence verifyCitation(Agents.Citation citation, List<WikipediaTools.Material> sources, Origin origin) {
        String quote = whitespace(citation.quote());
        if (quote.length() < 12 || quote.length() > 450) {
            return null;
        }
        return sources.stream().filter(source -> source.id().equals(citation.sourceId()))
                .filter(source -> whitespace(source.article().excerpt()).contains(quote))
                .map(source -> evidence(source, quote, origin)).findFirst().orElse(null);
    }

    private static String whitespace(String text) {
        return text == null ? "" : text.replaceAll("(?U)\\s+", " ").strip();
    }

    private static Finding technical(String reason) {
        return new Finding(Status.TECHNICAL, reason, List.of());
    }

    private static Evidence evidence(WikipediaTools.Material source, String quote, Origin origin) {
        return new Evidence(source.article().title(), source.article().url(), quote, origin);
    }

    private static CourtRecord courtRecord(Decision decision, Map<String, String> ids, boolean archived) {
        Finding windows = decision.windows();
        Verification mode = archived ? Verification.ARCHIVE : decision.mode();
        return new CourtRecord(decision.thesis(), decision.branch(), mode, decision.linux().status(), decision.linux().reason(),
                windows == null ? null : windows.status(), windows == null ? "" : windows.reason(),
                decision.evidence().stream().map(evidence -> new Exhibit(ids.get(evidence.url()), evidence.title(),
                        evidence.quote(), archived ? Origin.ARCHIVE : evidence.origin())).toList());
    }

    private static String render(Agents.Ruling ruling, Set<String> ids, List<List<String>> requiredReferences, String findings,
                                 List<CourtRecord> records) {
        boolean extended = records.stream().anyMatch(record -> record.branch() == Branch.D);
        boolean failedLink = records.stream().anyMatch(record -> record.branch() == Branch.B
                && record.mode() == Verification.SUBMITTED_LINKS);
        boolean currentLinks = records.stream().anyMatch(record -> record.mode() == Verification.SUBMITTED_LINKS);
        boolean singleLinkDispute = records.size() == 1 && records.getFirst().branch() == Branch.B;
        boolean unrelatedWindows = singleLinkDispute
                && !DebateMemory.normalize(records.getFirst().thesis()).contains("windows");
        List<String> paragraphs = new ArrayList<>(ruling.paragraphs().stream().map(part -> clean(part, 1_000))
                .map(part -> REFERENCE.matcher(part).replaceAll(match ->
                        ids.contains(match.group(1)) ? match.group() : ""))
                .filter(part -> !part.isBlank())
                .distinct().limit(singleLinkDispute ? 1 : 3).toList());
        Set<String> cited = REFERENCE.matcher(String.join("\n", paragraphs)).results()
                .map(match -> match.group(1)).collect(Collectors.toSet());
        boolean incomplete = requiredReferences.stream().anyMatch(group -> group.stream().noneMatch(cited::contains));
        boolean fallback = incomplete || paragraphs.isEmpty() || paragraphs.stream().anyMatch(
                part -> SOURCE_BLAME.matcher(part).find() || META.matcher(part).find()
                        || (unrelatedWindows && DebateMemory.normalize(part).contains("windows"))
                        || (!currentLinks && FALSE_SUBMISSION.matcher(part).find()));
        if (fallback) {
            paragraphs.clear();
            paragraphs.add(findings);
        }
        if (extended && !fallback) {
            paragraphs.set(0, "Поиск не подтвердил аналога в Windows для этого преимущества. " + paragraphs.getFirst());
        }
        if (extended && paragraphs.size() < 2) {
            paragraphs.add("Какую вашу задачу эта возможность решает лучше? Именно этот критерий "
                    + "и стоит сравнить, прежде чем отдавать Linux весь спор.");
        }
        if (failedLink) {
            int last = paragraphs.size() - 1;
            paragraphs.set(last, paragraphs.get(last) + " Свидетель, перечитайте собственную ссылку перед повторным слушанием.");
        }
        return String.join("\n\n", paragraphs);
    }

    private static String findings(Decision decision, Map<String, String> ids, boolean multiple) {
        Finding linux = decision.linux();
        String prefix = multiple ? "«" + decision.thesis() + "»\n" : "";
        List<Evidence> referenced = linux.evidence().isEmpty() ? decision.documents() : linux.evidence();
        String analysis = prefix + linux.reason() + cite(referenced, ids);
        Finding windows = decision.windows();
        if (windows != null) {
            analysis += " " + windows.reason() + cite(windows.evidence(), ids);
        }
        return analysis;
    }

    private static String cite(List<Evidence> evidence, Map<String, String> ids) {
        return evidence.stream().map(source -> " [" + ids.get(source.url()) + "]")
                .distinct().collect(Collectors.joining());
    }

    private static List<TextSource> textSources(WikipediaTools.Research research) {
        return research.materials().stream().map(material -> new TextSource(material.id(), material.article().title(),
                material.article().excerpt(), material.article().note())).toList();
    }

    private static String researchInput(WikipediaTools.Research research, List<Agents.Query> queries) {
        return Agents.json(Map.of("pages", textSources(research), "notes", research.notes(), "queries", queries));
    }

    private static List<Topic> topics(List<Work> work) {
        return work.stream().map(item -> new Topic(item.id(), item.claim().thesis(), item.claim().feature())).toList();
    }

    private static List<Agents.Query> usableQueries(List<Agents.Query> queries, List<Agents.Query> used, int limit) {
        if (queries == null) {
            return List.of();
        }
        Set<Agents.Query> seen = used.stream()
                .map(query -> new Agents.Query(query.language(), DebateMemory.normalize(query.text())))
                .collect(Collectors.toSet());
        return queries.stream().filter(Objects::nonNull)
                .filter(query -> "en".equals(query.language()) || "ru".equals(query.language()))
                .map(query -> new Agents.Query(query.language(), clean(query.text(), 180)))
                .filter(query -> !query.text().isBlank())
                .filter(query -> seen.add(new Agents.Query(query.language(), DebateMemory.normalize(query.text()))))
                .limit(limit).toList();
    }

    private static List<String> queryTexts(List<Agents.Query> queries) {
        return queries.stream().map(Agents.Query::text).toList();
    }

    private static String focus(List<Work> work, List<Agents.Query> queries) {
        return Stream.concat(work.stream().map(item -> item.claim().thesis() + " " + item.claim().feature()),
                queries.stream().map(Agents.Query::text)).collect(Collectors.joining(" "));
    }

    private static void debugResearch(Consumer<String> debug, String mode, WikipediaTools.Research research) {
        String titles = research.materials().stream().map(source -> clip(withoutControls(source.article().title()), 90))
                .collect(Collectors.joining(", "));
        debug.accept("[Wikipedia] " + mode + ", статей: " + research.materials().size()
                + ", сбоев: " + research.failures() + (titles.isBlank() ? "" : ". " + titles));
    }

    private void score(List<Decision> decisions) {
        if (decisions.isEmpty() || decisions.stream().anyMatch(decision -> decision.branch() == Branch.TECHNICAL)) {
            return;
        }
        Branch first = decisions.getFirst().branch();
        boolean linuxWins = first == Branch.D;
        if (decisions.stream().allMatch(decision -> (decision.branch() == Branch.D) == linuxWins)) {
            memory.award(first);
        }
    }

    private static String description(Status status) {
        return switch (status) {
            case CONFIRMED -> "подтверждено";
            case REFUTED -> "опровергнуто";
            case UNCONFIRMED -> "не подтверждено";
            case COMPARABLE -> "контраргументы найдены";
            case NONE -> "сопоставимые возможности не найдены";
            case TECHNICAL -> "техническая ошибка";
        };
    }

    private static String errorDetails(Throwable error) {
        for (int depth = 0; error != null && depth < 8; depth++, error = error.getCause()) {
            String type = error.getClass().getSimpleName();
            if (type.equals("AuthenticationException")) {
                return "DeepSeek отклонил API-ключ.";
            }
            if (type.equals("RateLimitException")) {
                return "DeepSeek ограничил частоту вызовов.";
            }
            if (type.contains("Timeout")) {
                return "Истекло время ожидания ответа.";
            }
            if (type.equals("HttpException") || type.equals("InvalidRequestException")) {
                return "DeepSeek отклонил запрос.";
            }
        }
        return "Не удалось получить или проверить ответ DeepSeek.";
    }

    static String clean(String text, int limit) {
        return text == null ? "" : clip(withoutControls(WikipediaTools.withoutUrls(text)).strip(), limit);
    }

    static String withoutControls(String text) {
        return text.replaceAll("[\\p{Cc}\\p{Cf}&&[^\\n\\t]]", "");
    }

    static String clip(String text, int limit) {
        if (text.length() <= limit) {
            return text;
        }
        int end = Character.isHighSurrogate(text.charAt(limit - 1)) ? limit - 1 : limit;
        return text.substring(0, end);
    }
}
