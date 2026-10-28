# ANLP Homework 2: Retrieval-Augmented Question Answering

## Steps to Run

Use Python 3.11 for compatibility with the project environment.

### 1. Install Dependencies

    cd ANLP-hw2
    pip install -r requirements.txt

### 2. Prepare the Data

    python scripts/ingest.py
    python scripts/chunk_documents.py
    python scripts/generate_embeddings.py

### 3. Evaluate Retrieval

    python scripts/evaluate_retrieval.py

### 4. Generate Answers

Available context types: `dense`, `sparse`, `closed_book`, `hybrid_linear`.

Change `--context_type` to select the desired mode.

    python scripts/generate_answers.py \
        --context_type hybrid_linear \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --output system_outputs/hybrid_linear_answers.json

### 5. Evaluate Generated Answers

    python scripts/evaluate_generation.py \
        --predictions system_outputs/hybrid_linear_answers.json

### 6. Generate Answers Using Qwen3-8B

    python scripts/generate_answers_qwen3_8b.py \
        --model Qwen/Qwen3-8B \
        --input results/hybrid_linear_title_results.json \
        --output system_outputs/predictions_qwen3_8b.json

### 7. Evaluate Qwen3-8B Answers

    python scripts/evaluate_generation.py \
        --predictions system_outputs/predictions_qwen3_8b.json