package lab;

import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;

import java.text.Normalizer;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Locale;

final class DebateMemory {
    private static final int CASE_LIMIT = 8;
    private final MessageWindowChatMemory conversation = MessageWindowChatMemory.withMaxMessages(10);
    private final ArrayDeque<Case> archive = new ArrayDeque<>();
    private int nextCase = 1;
    private int windows;
    private int linux;

    record Case(int id, Pipeline.Decision decision, String message, List<WikipediaTools.PageRef> links) {}
    record Summary(int id, String thesis, Pipeline.Branch branch, String finding, String argument, List<String> sources) {}

    String history() {
        List<String> messages = conversation.messages().stream().map(message -> switch (message) {
            case UserMessage user -> "Свидетель: " + Pipeline.clip(user.singleText(), 420);
            case AiMessage judge -> "Суд: " + Pipeline.clip(judge.text(), 420);
            default -> "";
        }).toList();
        return Agents.json(messages) + "\nРазобранные дела: " + archive();
    }

    String archive() {
        return Agents.json(archive.reversed().stream().map(entry -> {
            Pipeline.Decision decision = entry.decision();
            return new Summary(entry.id(), decision.thesis(), decision.branch(),
                    Pipeline.clip(decision.linux().reason(), 280),
                    decision.windows() == null ? "" : Pipeline.clip(decision.windows().reason(), 280),
                    decision.evidence().stream().map(Pipeline.Evidence::title).distinct().limit(3).toList());
        }).toList());
    }

    Case previous(Agents.Claim claim) {
        String thesis = normalize(claim.thesis());
        return archive.reversed().stream().filter(entry -> normalize(entry.decision().thesis()).equals(thesis))
                .findFirst().orElseGet(() -> archive.reversed().stream()
                        .filter(entry -> claim.previousId() != null && entry.id() == claim.previousId())
                        .findFirst().orElse(null));
    }

    Case latestSingleClaim() {
        Case last = archive.peekLast();
        if (last == null || archive.reversed().stream().skip(1).findFirst()
                .filter(entry -> entry.message().equals(last.message())).isPresent()) {
            return null;
        }
        return last;
    }

    void remember(String message, String reply) {
        conversation.add(UserMessage.from(message));
        conversation.add(AiMessage.from(reply));
    }

    void file(Pipeline.Decision decision, String message, List<WikipediaTools.PageRef> links) {
        if (archive.size() == CASE_LIMIT) {
            archive.removeFirst();
        }
        archive.addLast(new Case(nextCase++, decision, message, links));
    }

    void award(Pipeline.Branch branch) {
        if (branch == Pipeline.Branch.D) {
            linux++;
        } else {
            windows++;
        }
    }

    String score() {
        return "Windows %d : %d Linux".formatted(windows, linux);
    }

    void reset() {
        conversation.clear();
        archive.clear();
        nextCase = 1;
        windows = 0;
        linux = 0;
    }

    static String normalize(String text) {
        return Normalizer.normalize(text, Normalizer.Form.NFKC).toLowerCase(Locale.ROOT)
                .replaceAll("[^\\p{L}\\p{N}]+", " ").strip();
    }
}
