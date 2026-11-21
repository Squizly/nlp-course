import re

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

np.random.seed(42)
torch.manual_seed(42)

WORD1, WORD2 = "столбов", "силой"
MODEL_NAME = "ai-forever/rugpt3large_based_on_gpt2"

PROMPT = (
    "Водитель не справился с управлением на мокрой дороге, машину занесло, "
    "и она на полной скорости врезалась в один из придорожных"
)
SEED = 17


def load_tokenizer_and_model(model_name_or_path):
    return GPT2Tokenizer.from_pretrained(
        model_name_or_path
    ), GPT2LMHeadModel.from_pretrained(model_name_or_path)


def generate(
    model, tok, text,
    do_sample=True, max_length=100, repetition_penalty=5.0,
    top_k=5, top_p=0.95, temperature=1,
    num_beams=None,
    no_repeat_ngram_size=3
    ):
  input_ids = tok.encode(text, return_tensors="pt")
  print(model.generate.__globals__['__file__'])
  out = model.generate(
      input_ids,
      max_length=max_length,
      repetition_penalty=repetition_penalty,
      do_sample=do_sample,
      top_k=top_k, top_p=top_p, temperature=temperature,
      num_beams=num_beams, no_repeat_ngram_size=no_repeat_ngram_size
      )
  return list(map(tok.decode, out))


def check(text):
    words = re.findall(r"[а-яё]+", text.lower())
    for i, w in enumerate(words):
        if w == WORD1 and WORD2 in words[i + 1:]:
            return True
    return False


tok, model = load_tokenizer_and_model(MODEL_NAME)

torch.manual_seed(SEED)
text = generate(
    model, tok, PROMPT,
    max_length=150, repetition_penalty=1.0,
    top_k=50, top_p=0.95, temperature=1.1,
    num_beams=1,
)[0]

print("prompt:", PROMPT)
print("seed:", SEED)
print(text)
print("Пара найдена:", check(text))