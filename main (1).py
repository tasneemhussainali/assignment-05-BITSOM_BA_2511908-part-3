"""
main.py — Part 3 NLP Full Pipeline Runner
==========================================
Executes all 6 tasks end-to-end:
    Task 1 → Dataset Understanding
    Task 2 → Text Preprocessing
    Task 3 → Text Vectorization (BoW, TF-IDF, Sequences)
    Task 4 → Baseline Models (Naive Bayes, Logistic Regression)
    Task 5 → LSTM Sequence Model
    Task 6 → Attention & Transformer Reflection

SETUP:
    1. pip install -r requirements.txt
    2. Set DATA_PATH below to your dataset CSV
    3. Set TEXT_COL and LABEL_COL (or leave as None for auto-detect)
    4. python main.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATA_PATH  = "data/dataset.csv"   # ← UPDATE: path to your dataset
TEXT_COL   = None                 # ← UPDATE or leave None for auto-detect
LABEL_COL  = None                 # ← UPDATE or leave None for auto-detect
TRAIN_LSTM = True                 # Set False to skip LSTM training (faster)
# ──────────────────────────────────────────────────────────────────────────────

from task1_dataset_understanding  import run_exploration
from task2_preprocessing          import run_preprocessing
from task3_vectorization          import run_vectorization
from task4_baseline_model         import run_baseline
from task5_sequence_model         import run_sequence_model
from task6_attention_transformers import run_reflection


def main():
    print("\n" + "█" * 62)
    print("  PART 3: NLP AND SEQUENCE MODELING — FULL PIPELINE")
    print("█" * 62)

    # ── TASK 1 ──────────────────────────────────────────────────────
    result = run_exploration(DATA_PATH, TEXT_COL, LABEL_COL)
    if result is None or (isinstance(result, tuple) and result[0] is None):
        print("\n  ⚠  Dataset required. Update DATA_PATH in main.py.")
        return
    df, text_col, label_col = result

    # ── TASK 2 ──────────────────────────────────────────────────────
    df_clean = run_preprocessing(df, text_col)

    # ── TASK 3 ──────────────────────────────────────────────────────
    X_bow, X_tfidf, X_seq, bow_vec, tfidf_vec, tokenizer = \
        run_vectorization(df_clean, text_col="clean_text")

    # ── TASK 4 ──────────────────────────────────────────────────────
    class_names = df_clean[label_col].unique().tolist()
    run_baseline(X_bow, X_tfidf, df_clean[label_col], class_names)

    # ── TASK 5 ──────────────────────────────────────────────────────
    run_sequence_model(X_seq, df_clean[label_col], tokenizer,
                       class_names, try_train=TRAIN_LSTM)

    # ── TASK 6 ──────────────────────────────────────────────────────
    run_reflection()

    print("\n" + "█" * 62)
    print("  ALL TASKS COMPLETE  —  outputs saved to outputs/ folder")
    print("█" * 62 + "\n")


if __name__ == "__main__":
    main()
