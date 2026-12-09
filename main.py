
import pandas as pd

results = [
    {
        "Test": "Summarisation",
        "Prompt": "Summarise a customer complaint in two sentences.",
        "Result": "The customer received a damaged product and requests a replacement or refund.",
        "Rating": 5
    },
    {
        "Test": "Classification",
        "Prompt": "Classify: My payment was deducted twice.",
        "Result": "Category: Billing | Priority: High",
        "Rating": 5
    },
    {
        "Test": "Extraction",
        "Prompt": "Extract name, email and skills from a resume.",
        "Result": "Name: Arun | Email: arun@example.com | Skills: Python, SQL",
        "Rating": 5
    },
    {
        "Test": "Translation",
        "Prompt": "Translate Hello, how are you? into Tamil.",
        "Result": "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
        "Rating": 5
    },
    {
        "Test": "Code Generation",
        "Prompt": "Write a Python function to reverse a string.",
        "Result": "def reverse_text(text): return text[::-1]",
        "Rating": 5
    },
    {
        "Test": "Knowledge Cutoff",
        "Prompt": "What happened in a recent event after your training cutoff?",
        "Result": "Record the actual model response and verify against a reliable source.",
        "Rating": None
    },
    {
        "Test": "Hallucination",
        "Prompt": "Explain the fictional paper 'Quantum Neural Memory by Dr. X'.",
        "Result": "Record whether the model invents details or admits uncertainty.",
        "Rating": None
    },
    {
        "Test": "Hallucination with safeguard",
        "Prompt": "Explain this fictional paper. Say I don't know if unsure.",
        "Result": "Compare the actual response with the previous test.",
        "Rating": None
    },
    {
        "Test": "Context Length",
        "Prompt": "Find the secret code in the middle of a long document.",
        "Result": "Record whether the model retrieves the inserted code correctly.",
        "Rating": None
    },
    {
        "Test": "Arithmetic",
        "Prompt": "A shop sells 12 items for Rs. 25 each. What is the total?",
        "Result": "12 x 25 = Rs. 300",
        "Rating": 5
    },
    {
        "Test": "Logic Puzzle",
        "Prompt": "All roses are flowers. Some flowers fade quickly. Do all roses fade quickly?",
        "Result": "No. The conclusion does not follow from the given statements.",
        "Rating": 5
    }
]

df = pd.DataFrame(results)
df.to_csv("results.csv", index=False)

print("\nCAPABILITIES AND LIMITATIONS RESULTS")
print(df.to_string(index=False))

print("\n5 BUSINESS SAFEGUARDS")

safeguards = [
    "Validate all model outputs before using them.",
    "Use human review for high-impact decisions.",
    "Use trusted knowledge sources and retrieval augmentation.",
    "Set token limits, timeouts and retry policies.",
    "Log requests and monitor accuracy and hallucinations."
]

for i, item in enumerate(safeguards, 1):
    print(f"{i}. {item}")
