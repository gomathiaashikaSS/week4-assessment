
from transformers import pipeline

print("BERT FILL MASK")

fill_mask = pipeline(
    "fill-mask",
    model="google-bert/bert-base-uncased"
)

bert_result = fill_mask(
    "Artificial intelligence is [MASK]."
)

for result in bert_result[:3]:
    print(result["sequence"], result["score"])


print("\nGPT-2 TEXT GENERATION")

generator = pipeline(
    "text-generation",
    model="openai-community/gpt2"
)

gpt_result = generator(
    "Artificial intelligence will",
    max_new_tokens=40,
    do_sample=False
)

print(gpt_result[0]["generated_text"])
