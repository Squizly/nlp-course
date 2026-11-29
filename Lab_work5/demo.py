import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed

from processor import MedievalKnightLogitsProcessor


MODEL = "ai-forever/rugpt3medium_based_on_gpt2"
SEED = 7
PROMPTS = (
    "Для приготовления вкусного борща необходимо",
    "Сегодня утром я проснулся и",
    "Вчера я отправился в магазин, чтобы",
    "Лучший способ познакомиться с девушкой — это",
    "Чтобы успешно сдать экзамен, необходимо",
)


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
