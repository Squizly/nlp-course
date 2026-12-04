import re
from collections import defaultdict

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, set_seed,
)

MODEL = "ai-forever/rugpt3medium_based_on_gpt2"
SEED = 7
PROMPTS = (
    "Для приготовления вкусного борща необходимо",
    "Сегодня утром я проснулся и",
    "Вчера я отправился в магазин, чтобы",
    "Лучший способ познакомиться с девушкой — это",
    "Чтобы успешно сдать экзамен, необходимо",
)

DEFAULT_BOOST = 7.5
DEFAULT_FOCUS_BONUS = 2.0
DEFAULT_SUPPRESSION = 4.5

VOCATIVES = {"милорд", "миледи", "государь", "сир", "ваше величество", "добрый рыцарь"}
WEAK_MARKERS = {"господин", "достоинство", "слава", "долг", "замок", "весьма", "ведать", "ибо"}

HIGHLIGHT = {
    "обращения": (
        "милорд|милорда|милорду", "миледи", "государь|государя|государю",
        "господин|господина|господину", "сир", "ваше величество|вашего величества",
        "добрый рыцарь|доброго рыцаря", "благородный господин", "сударь", "сударыня",
    ),
    "добродетели": (
        "честь|чести|честью", "доблесть|доблести|доблестью", "отвага|отваги|отвагу",
        "храбрость|храбрости|храбростью", "верность|верности", "благородство|благородства",
        "достоинство|достоинства", "слава|славы|славу", "подвиг|подвига|подвиги",
        "клятва|клятву|клятвой", "долг|долга|долгу",
    ),
    "антураж": (
        "королевство|королевства|королевстве", "замок|замка|замке|замки",
        "крепость|крепости", "трон|трона|троне", "корона|короны|корону",
        "меч|меча|мечом|мечи", "щит|щита|щитом", "доспехи|доспехов|доспехах",
        "рыцарь|рыцаря|рыцарю|рыцари|рыцарей", "дракон|дракона|драконы|драконов",
        "оруженосец|оруженосца", "герб|герба", "турнир|турнира|турнире",
        "таверна|таверны|таверне|таверну", "трактир|трактира|трактире",
        "сокровище|сокровища", "свиток|свитка|свитки", "гонец|гонца",
        "король|короля|королю", "придворный|придворные", "пиршество|пиршества",
        "конь|коня|коне", "стража|стражи|стражу",
    ),
    "обороты": (
        "извольте|изволь", "соблаговолите", "воистину", "дабы", "ибо", "посему",
        "нынче", "надлежит", "надобно", "сие|сей", "оный|оная|оное",
        "весьма", "коли", "ежели", "негоже", "дозволено", "велено", "клянусь", "ведать",
        "благоволите", "с позволения", "сей же час",
    ),
    "драматизм": (
        "о небеса", "во имя чести", "клянусь мечом", "волею судьбы",
        "славный подвиг|славного подвига", "славься", "честь имею", "да будет так",
        "клянусь честью", "слово рыцаря", "во славу короны", "по велению короля",
        "честное слово рыцаря", "перед лицом опасности",
    ),
}

SUPPRESS = (
    "смартфон|смартфона|смартфоне|смартфоны", "компьютер|компьютера|компьютере",
    "интернет|интернета|интернете", "приложение|приложения|приложении",
    "гаджет|гаджеты", "браузер|браузере", "мессенджер|мессенджере",
    "аккаунт|аккаунта", "сайт|сайта|сайте|сайты", "онлайн", "wi-fi|вай-фай",
    "ноутбук|ноутбука|ноутбуке", "телефон|телефона|телефоне|телефоны", "стартап|стартапы",
    "офис|офиса|офисе", "менеджер|менеджера|менеджеры", "дедлайн|дедлайна|дедлайны",
    "маркетинг|маркетинга", "митинг|митинга|митинге", "презентация|презентацию|презентации",
    "корпоратив|корпоратива", "бизнес|бизнеса|бизнесе", "оптимизация|оптимизации",
    "кейс|кейса|кейсы",
    "хайп|хайпа", "кринж|кринжа", "мем|мема|мемы|мемов", "прикол|прикола|приколы",
    "жиза", "рофл|рофлы", "чел|чела", "имба", "топчик", "вайб|вайба",
    "челлендж|челленджа", "лайк|лайки|лайков", "репост|репосты", "блогер|блогера|блогеры",
)

NEXT_CATEGORY = {
    "обращения": "обороты",
    "обороты": "добродетели",
    "добродетели": "антураж",
    "антураж": "драматизм",
    "драматизм": "обращения",
}


def token_paths(tokenizer, form):
    """Варианты начала слова после пробела и после готового разделителя"""
    cases = {form, form.capitalize(), form.title(), form.upper()}
    for variant in sorted(cases):
        for space in (" ", ""):
            path = tuple(tokenizer.encode(space + variant, add_special_tokens=False))
            if path:
                yield path, not space


class MedievalKnightLogitsProcessor(LogitsProcessor):
    def __init__(
        self, tokenizer, prompt_len, boost=DEFAULT_BOOST, focus_bonus=DEFAULT_FOCUS_BONUS,
        suppression=DEFAULT_SUPPRESSION, repeat_penalty=2.5, window=36,
    ):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.boost = boost
        self.focus_bonus = focus_bonus
        self.suppression = suppression
        self.repeat_penalty = repeat_penalty
        self.window = window
        self.words = {}
        self.steps = defaultdict(list)
        self.comma = tokenizer.encode(",", add_special_tokens=False)[0]

        for category, groups in (*HIGHLIGHT.items(), (None, SUPPRESS)):
            for group in groups:
                lexeme = group.split("|")[0]
                for form in group.split("|"):
                    if category is not None:
                        self.words[form] = (category, lexeme)
                    for path, bare in token_paths(tokenizer, form):
                        for i, token in enumerate(path):
                            self.steps[path[:i]].append(
                                (token, category, lexeme, bare, len(path), form in VOCATIVES)
                            )

        forms = sorted(self.words, key=len, reverse=True)
        patterns = [re.escape(form).replace(r"\ ", r"\s+") for form in forms]
        self.pattern = re.compile(rf"(?<!\w)(?:{'|'.join(patterns)})(?!\w)", re.IGNORECASE)
        self.max_prefix = max(map(len, self.steps))

    def _decode(self, tokens):
        return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        end = input_ids.shape[1]
        generated = end - self.prompt_len
        start = max(self.prompt_len, end - self.window)
        offset = max(0, min(start, end - self.max_prefix) - 4)
        for row, tokens in enumerate(input_ids[:, offset:].tolist()):

            left = self._decode(tokens[:start - offset])[-1:]
            history = left + self._decode(tokens[start - offset:])
            matches = [
                m for m in self.pattern.finditer(history)
                if m.start() >= len(left)
            ]
            forms = [" ".join(m.group().lower().split()) for m in matches]
            seen = [self.words[form] for form in forms]
            recent = {lexeme for _, lexeme in seen}
            markers = [(m.end(), category) for m, (category, lexeme) in zip(matches, seen)
                       if lexeme not in WEAK_MARKERS]

            last_end, last_category = markers[-1] if markers else (0, None)
            focus = NEXT_CATEGORY.get(last_category, "обороты")
            gap = len(re.findall(r"\w+", history[last_end:])) if markers else 6
            spacing = min(1.0, 0.30 + 0.14 * gap)
            addressed = any(form in VOCATIVES for form in forms)

            changes = {}
            for depth in range(min(generated, self.max_prefix) + 1):
                prefix = tuple(tokens[-depth:]) if depth else ()
                steps = self.steps.get(prefix)
                if not steps:
                    continue
                before = tokens[:-depth] if depth else tokens
                ending = self._decode(before[-4:])
                char = ending[-1:]
                boundary = not char or not re.match(r"\w", char)
                for token, category, lexeme, bare, length, vocative in steps:
                    if token >= scores.shape[1] or (bare and not boundary):
                        continue
                    complete = depth + 1 == length
                    if category is None:
                        delta = -self.suppression * (1.0 if complete else 0.15)
                    else:
                        strength = self.boost + self.focus_bonus * (category == focus)
                        if lexeme in WEAK_MARKERS:
                            strength *= 0.45
                        elif category == "обороты":
                            strength *= 0.75
                        if depth == 0:
                            strength *= spacing
                        if vocative and not addressed and ending.rstrip().endswith((",", "—")):
                            strength += self.boost * 1.05
                        if lexeme in recent:
                            strength = -self.repeat_penalty
                        delta = strength * (1.0 if complete else 0.35 + 0.6 * depth / length)

                    rule = (depth, complete, category is None, delta)
                    if token not in changes or rule > changes[token]:
                        changes[token] = rule

            if changes:
                ids = torch.tensor(list(changes), device=scores.device)
                deltas = scores.new_tensor([rule[-1] for rule in changes.values()])
                original = scores[row, ids]
                ceiling = scores[row].max() + 0.8
                scores[row, ids] = torch.minimum(original + deltas, ceiling)

            if self.comma < scores.shape[1]:
                if (matches and matches[-1].end() == len(history) and forms[-1] in VOCATIVES
                        and history[:matches[-1].start()].rstrip().endswith((",", "—"))):
                    scores[row, self.comma] += self.boost * 0.65
                elif not addressed and gap >= 4 and history[-1:].isalpha():
                    scores[row, self.comma] += self.boost * 0.22
        return scores


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()
    gen_kwargs = dict(
        max_new_tokens=55,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        processor = MedievalKnightLogitsProcessor(tokenizer, prompt_len)
        print("\n" + "=" * 70)
        print("Промпт:", prompt)

        for label, processors in (
            ("Обычная генерация", LogitsProcessorList()),
            ("Средневековый рыцарь", LogitsProcessorList([processor])),
        ):
            set_seed(SEED)
            with torch.inference_mode():
                output = model.generate(**inputs, **gen_kwargs, logits_processor=processors)
            text = tokenizer.decode(
                output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            print(f"\n === {label} === \n\n{text}", flush=True)


if __name__ == "__main__":
    main()
