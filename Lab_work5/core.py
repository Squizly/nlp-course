import torch
import transformers
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList, set_seed,
)
import warnings

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

MODEL_NAME = "ai-forever/rugpt3small_based_on_gpt2"
MAX_NEW_TOKENS = 100
DEMO_SEED = 42
BASE_BONUS = 4.1
HYPE_GROWTH = 0.05
MAX_BONUS = 4.5
EXCLAMATION_GROWTH = 0.4
MAX_EXCLAMATION_BONUS = 2.0
BORING_PENALTY = 3.0
SALES_BONUS = 6.0
SALES_START_FRACTION = 0.75

HYPE_WORDS = [
    "успех", "успеха", "успехом", "успешный", "миллион", "миллионы", "миллионов",
    "большие", "деньги", "заработать", "доход", "бизнеса", "изобилие",
    "мечта", "мечты", "мечту", "энергия", "энергии", "вселенная", "вселенной",
    "мышление", "вибрации", "секрет", "свобода", "жизни", "изменить", "счастье",
    "уникальный", "шанс", "хотите",
]
BORING_WORDS = [
    "работа", "работу", "работы", "работать", "труд", "учёба", "диплом", "налоги",
    "налогов", "ипотека", "кредит", "бюджет", "бухгалтер", "риск", "возможно",
    "вероятно", "исследования", "статистика", "наука", "доказательства", "терпение",
    "постепенно", "реальность", "проверка", "отчёт", "понедельник", "будильник",
]
TABU_WORDS = [
    "развод", "развода", "обман", "обмана", "обмануть", "мошенник", "мошенники",
    "мошенничество", "пирамида", "пирамиды", "банкротство", "банкротства", "банкрот",
    "долги", "долгов", "убытки", "убытков", "ложь", "лжи", "провал", "скандал",
    "жалобы", "возврат", "возврата", "штраф", "крах", "лохотрон",
]
SALES_WORDS = [
    "курс", "курса", "курсы", "скидка", "скидки", "скидкой", "сегодня", "только",
    "осталось", "места", "мест", "купить", "ссылка", "ссылке", "профиле",
    "подписывайся", "вебинар", "марафон", "тариф", "всего", "рублей", "предзапись",
    "бонус", "подарок", "цена", "записаться", "обучение", "стоимость", "составляет",
    "тысячу",
]


def words_to_token_ids(tokenizer, words, only_whole_words):
    """Собираем уникальные id, чтобы один токен не получил бонус несколько раз."""
    token_ids = set()
    for word in words:
        variants = [word, " " + word, word.capitalize(), " " + word.capitalize()]
        for variant in variants:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if not ids:
                continue
            if only_whole_words and len(ids) != 1:
                continue
            first = tokenizer.decode([ids[0]]).strip()
            if len(first) < 3 and word != "!":
                continue
            token_ids.add(ids[0])
    return sorted(token_ids)


class InfoGypsyLogitsProcessor(LogitsProcessor):
    
    def __init__(self, tokenizer, prompt_len, max_new_tokens, device):
        self.prompt_len = prompt_len
        self.max_new_tokens = max_new_tokens

        def make_ids(words, only_whole_words=False):
            ids = words_to_token_ids(tokenizer, words, only_whole_words)
            return torch.tensor(ids, dtype=torch.long, device=device)

        self.hype_ids = make_ids(HYPE_WORDS)
        self.exclamation_ids = make_ids(["!"], only_whole_words=True)
        self.boring_ids = make_ids(BORING_WORDS)
        self.tabu_ids = make_ids(TABU_WORDS, only_whole_words=True)
        self.sales_ids = make_ids(SALES_WORDS)

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_len:]
        step = generated.shape[1]

        hype_count = torch.isin(generated, self.hype_ids).sum(dim=1)
        bonus = (BASE_BONUS + HYPE_GROWTH * hype_count).clamp(max=MAX_BONUS)
        exclamation = (EXCLAMATION_GROWTH * hype_count).clamp(max=MAX_EXCLAMATION_BONUS)

        scores[:, self.hype_ids] += bonus.unsqueeze(1)
        scores[:, self.exclamation_ids] += exclamation.unsqueeze(1)
        scores[:, self.boring_ids] -= BORING_PENALTY
        scores[:, self.tabu_ids] = -float("inf")

        if step >= self.max_new_tokens * SALES_START_FRACTION:
            scores[:, self.sales_ids] += SALES_BONUS
        return scores


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    prompts = [
        "Сегодня я хочу рассказать вам про",
        "В нашем городе недавно открылся",
        "Вчера утром я вышел из дома и",
    ]

    for number, prompt in enumerate(prompts, start=1):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        processor = InfoGypsyLogitsProcessor(tokenizer, prompt_len, MAX_NEW_TOKENS, device)

        modes = [
            ("Без процессора", None),
            ("С процессором (продажник)", LogitsProcessorList([processor])),
        ]
        print(f"Промпт {number}")
        print()
        for title, rules in modes:
            set_seed(DEMO_SEED)
            outputs = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.9,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.eos_token_id,
                logits_processor=rules,
            )
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"{title} : {text}")
            print()