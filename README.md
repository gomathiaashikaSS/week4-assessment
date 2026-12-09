# Week 4 – Large Language Models (LLM) Assessment

## Project Overview

This project explores the fundamentals and practical applications of Large Language Models (LLMs). It covers foundation model comparison, tokenization, cost estimation, LLM capabilities and limitations, Transformer architecture, attention mechanisms, and prompt engineering.

The assessment is divided into four tasks, combining theoretical research, Python implementation, experiments, and evaluation.

## Objectives

- Compare GPT, Claude, Llama, and Gemini model families.
- Understand tokenization, context windows, and API cost estimation.
- Evaluate LLM capabilities and limitations through practical experiments.
- Implement self-attention and multi-head attention using NumPy.
- Understand positional encoding and Transformer architectures.
- Compare prompt engineering techniques and structured outputs.
- Validate model-generated outputs using Pydantic.

## Project Structure

```text
week4_assessment/
│
├── prompts/
│   ├── classification_v1.txt
│   ├── classification_v2.txt
│   └── classification_v3.txt
│
├── golden_tickets.csv
├── resumes.json
├── Structured extraction.json
│
├── task2_capabilities.py
├── resume_validation.py
├── attention.py
├── positional_encoding.py
├── bert_gpt_demo.py
│
├── requirements.txt
├── README.md
│
└── results/
    ├── task2_results.csv
    ├── model_comparison.csv
    └── attention_matrix.png
```

*Note: The structure above describes the planned project files. Some scripts and result files may be added as the remaining tasks are completed.*

## Task 1 – Foundation Models, Tokens and Cost Estimation

### Activities

- Compared GPT, Claude, Llama, and Gemini model families.
- Researched model ownership, availability, context windows, and strengths.
- Used the `tiktoken` library to count tokens in different types of text.
- Compared word counts and token counts.
- Implemented an API cost estimation function.
- Calculated estimated monthly costs for 1,000 chats per day.
- Compared text sizes against 8K and 128K context windows.
- Recommended models for public customer support and private on-premises deployment.

### Key Concepts

- Foundation models
- Tokenization
- Context windows
- Input and output token pricing
- Model deployment

## Task 2 – LLM Capabilities and Limitations

### Activities

Evaluated LLM performance using five common tasks:

1. Summarization
2. Classification
3. Information extraction
4. Translation
5. Code generation

Additional experiments:

- Knowledge-cutoff testing
- Hallucination testing
- Prompt-based hallucination reduction
- Long-context information retrieval
- Multi-step arithmetic reasoning
- Logic puzzle evaluation

### Business Safeguards

- Validate model-generated outputs.
- Verify important facts against trusted sources.
- Avoid sharing confidential information.
- Use human review for high-impact decisions.
- Apply input validation and error handling.

## Task 3 – Transformer Architecture and Attention

### Activities

- Implemented single-head self-attention using NumPy.
- Calculated Query, Key, and Value matrices.
- Applied scaled dot-product attention.
- Implemented row-wise softmax.
- Verified that attention weights sum to 1.
- Implemented multi-head attention.
- Generated sinusoidal positional encodings.
- Explored BERT fill-mask and GPT-2 text-generation examples.
- Compared encoder-only and decoder-only architectures.
- Compared Transformers with RNNs.

### Attention Formula

Scaled dot-product attention:

Attention(Q, K, V) = softmax(QKᵀ / √dₖ)V

## Task 4 – Prompt Engineering and Structured Output

### Activities

- Created a golden dataset of 15 support tickets.
- Compared three classification prompt versions:
  - V1: Basic prompt
  - V2: Role-based prompt with instructions and constraints
  - V3: Few-shot prompt with examples
- Evaluated classification accuracy.
- Compared chain-of-thought-style instructions with direct answers on word problems.
- Tested creative generation with different temperature values.
- Compared different top-p settings.
- Extracted structured resume information.
- Compared plain prompting with JSON mode.
- Validated outputs using `json.loads` and Pydantic.
- Tested and improved poorly designed prompts.

### Classification Dataset

The `golden_tickets.csv` dataset contains:

- Ticket ID
- Ticket description
- Expected category
- Expected priority

### Resume Extraction Schema

```json
{
  "name": "Candidate Name",
  "skills": ["Python", "Machine Learning"],
  "years_experience": 2
}
```

## Technologies Used

- Python 3.13
- NumPy
- Pandas
- Matplotlib
- PyTorch
- Hugging Face Transformers
- tiktoken
- OpenAI API
- Pydantic
- python-dotenv
- Git and GitHub

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/gomathiaashikaSS/week4-assessment.git
```

### 2. Navigate to the project folder

```bash
cd week4-assessment
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API credentials

If an experiment requires an OpenAI API key, create a `.env` file:

```env
OPENAI_API_KEY=your_api_key_here
```

Never commit API keys or other secrets to GitHub.

## Running the Project

Run individual scripts from the project directory:

```bash
python task2_capabilities.py
```

```bash
python attention.py
```

```bash
python positional_encoding.py
```

```bash
python resume_validation.py
```

Run only the scripts that have been created and completed.

## Evaluation and Results

The assessment evaluates:

- Model comparison and token-counting accuracy.
- Cost estimation calculations.
- LLM task performance and limitations.
- Attention matrix calculations.
- Positional encoding implementation.
- Prompt classification accuracy.
- JSON validity and schema validation.
- Experimental observations and conclusions.

Actual experimental outputs and measured accuracy should be documented in the relevant result files.

## Learning Outcomes

By completing this project, I gained practical experience in:

- Understanding foundation models and their capabilities.
- Working with tokens and context windows.
- Estimating LLM API costs.
- Identifying hallucinations and model limitations.
- Understanding Transformer architecture.
- Implementing attention mechanisms.
- Designing effective prompts.
- Generating and validating structured JSON outputs.
- Evaluating LLM performance through experiments.

## Author

**Gomathi Aashika**

GitHub: [gomathiaashikaSS](https://github.com/gomathiaashikaSS)

---

*Week 4 – LLM Hands-on Assessment*
