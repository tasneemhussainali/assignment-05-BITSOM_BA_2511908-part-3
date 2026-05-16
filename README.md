# Part 3: NLP and Sequence Modeling Mini Project

> **Dataset:** Text classification dataset (e.g., sentiment analysis, topic classification)
> **Framework:** scikit-learn · TensorFlow/Keras · Python 3.10+

---

## Project Structure

```
part3_nlp/
├── main.py                          ← Run everything from here
├── requirements.txt
├── README.md                        ← This file (Task 6 write-up included)
├── src/
│   ├── task1_dataset_understanding.py
│   ├── task2_preprocessing.py
│   ├── task3_vectorization.py
│   ├── task4_baseline_model.py
│   ├── task5_sequence_model.py
│   └── task6_attention_transformers.py
├── data/
│   └── dataset.csv                  ← Place your dataset here
└── outputs/                         ← All plots and results saved here
    ├── class_distribution.png
    ├── text_length_distribution.png
    ├── preprocessing_comparison.png
    ├── tfidf_top_words.png
    ├── vectorization_comparison.png
    ├── nb_bow_confusion_matrix.png
    ├── lr_tfidf_confusion_matrix.png
    ├── baseline_comparison.png
    ├── lstm_architecture.png
    └── lstm_training_curves.png
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your CSV dataset in data/dataset.csv
#    Expected: a text column + a label column

# 3. Run all tasks
python main.py
```

To run tasks individually:
```bash
python src/task1_dataset_understanding.py
python src/task2_preprocessing.py
python src/task6_attention_transformers.py
```

---

## Task 1: Dataset Understanding

The pipeline auto-detects the text and label columns by scanning column types and average character lengths. It produces:

- Record count and column overview
- Class distribution with counts and percentages
- Text length statistics (mean, median, min, max, 95th percentile)
- Imbalance ratio analysis
- Sample records per class

> Outputs: `class_distribution.png`, `text_length_distribution.png`

---

## Task 2: Text Preprocessing

A full cleaning pipeline applied in sequence:

| Step | Operation | Example |
|------|-----------|---------|
| 1 | **Lowercase** | `"GREAT Movie!"` → `"great movie!"` |
| 2 | **Remove HTML** | `"<br>text"` → `"text"` |
| 3 | **Remove URLs** | `"visit https://x.com"` → `"visit"` |
| 4 | **Remove emails** | `"mail@x.com"` → `""` |
| 5 | **Remove special chars** | `"great!!!"` → `"great"` |
| 6 | **Normalize whitespace** | `"a  b"` → `"a b"` |
| 7 | **Tokenize** | `"great film"` → `["great", "film"]` |
| 8 | **Stopword removal** | `["the", "great", "film"]` → `["great", "film"]` |
| 9 | **Padding/Truncation** | sequences padded to max_len=100 |

Stopwords are built-in (no NLTK download needed) — ~120 common English function words.

> Output: `preprocessing_comparison.png`

---

## Task 3: Text Vectorization

### Why Must Text Be Converted to Vectors?

Machine learning models are fundamentally mathematical — they compute dot products, gradients, and matrix multiplications. None of these operations are defined on raw strings. Vectorization solves three problems:

1. **Numerical input required** — Models accept only numbers
2. **Fixed-length input** — Neural networks need consistent input shapes; vectorization standardizes variable-length text
3. **Semantic encoding** — Good methods like TF-IDF and embeddings encode *meaning*, not just presence

### Three Vectorization Methods

| Method | Output | Captures Order? | Captures Semantics? | Sparsity |
|--------|--------|-----------------|---------------------|----------|
| **Bag of Words** | Word count matrix | ❌ | ❌ | Very high |
| **TF-IDF** | Weighted word scores | ❌ | Partial | High |
| **Tokenizer + Embedding** | Integer sequences → dense vectors | ✅ | ✅ | Dense |

**BoW** counts raw word occurrences. "The movie was great" and "great movie" get identical vectors — word order is lost.

**TF-IDF** weights words by how distinctive they are to each document. A word appearing in every document gets a near-zero score; a word appearing in just a few gets a high score.

**Tokenizer sequences** convert each word to an integer index, then an Embedding layer learns a dense 64-dimensional vector for each word. Similar words end up near each other in embedding space ("good" ≈ "great" ≈ "excellent").

> Outputs: `tfidf_top_words.png`, `vectorization_comparison.png`

---

## Task 4: Baseline Models

### Model 1: Naive Bayes + Bag of Words
Naive Bayes applies Bayes' theorem with the (naive) assumption that features are independent. For text classification it works surprisingly well because word co-occurrences often aren't necessary for class prediction.

### Model 2: Logistic Regression + TF-IDF (with bigrams)
Logistic Regression learns a weight for each TF-IDF feature using gradient descent. Adding bigrams (two-word phrases) captures phrases like "not good" and "very bad" that unigrams miss.

### Evaluation Metrics

| Metric | Definition |
|--------|------------|
| **Accuracy** | Correct predictions / Total predictions |
| **Precision** | True positives / (True positives + False positives) |
| **Recall** | True positives / (True positives + False negatives) |
| **F1** | Harmonic mean of Precision and Recall |

5-fold cross-validation is used to ensure accuracy estimates are robust and not dependent on a single random split.

> Outputs: `nb_bow_confusion_matrix.png`, `lr_tfidf_confusion_matrix.png`, `baseline_comparison.png`

---

## Task 5: LSTM Sequence Model

### Architecture

```
Input: Integer sequences (batch_size × 100)
    ↓
Embedding (vocab_size → 64 dimensions)
    ↓
Bidirectional LSTM (64 units × 2 directions = 128)
    ↓
LSTM (32 units)
    ↓
GlobalMaxPooling1D
    ↓
Dense (64, ReLU) → Dropout (0.4)
    ↓
Output: Softmax (num_classes)
```

**Why each layer?**

- **Embedding**: Learns dense semantic representations from context. Word integers → meaningful continuous vectors. "Terrible" and "awful" will have similar vectors after training.
- **Bidirectional LSTM**: Processes the sequence left-to-right AND right-to-left. For sentiment, "not good" requires seeing both words — bidirectionality ensures both directions are captured.
- **LSTM**: Further compresses the bidirectional output. LSTM gates (forget, input, output) learn which information to carry forward.
- **GlobalMaxPooling1D**: Picks the strongest signal at any position in the sequence — good for classification where a key phrase anywhere changes the label.
- **Dropout**: Randomly zeros 40% of neurons during training to prevent memorization.
- **Softmax output**: Converts raw scores to class probabilities summing to 1.0.

**Loss Function:** `sparse_categorical_crossentropy` — measures the gap between predicted probability and the true label; pushes the correct class probability toward 1.0.

**Optimizer:** Adam — adapts learning rate per parameter, converges faster than plain SGD.

**Callbacks:**
- `EarlyStopping` — stops if validation loss doesn't improve for 4 epochs; restores best weights
- `ReduceLROnPlateau` — halves learning rate when stuck on a plateau

> Outputs: `lstm_architecture.png`, `lstm_training_curves.png`

---

## Task 6: Attention and Transformer Reflection

### 1. Why RNNs Struggle with Long-Term Dependencies

A vanilla RNN passes a hidden state `h_t = tanh(W·h_{t-1} + U·x_t)` forward at each step. Two problems arise with long sequences:

**Vanishing gradients:** During backpropagation through time (BPTT), gradients are multiplied at every time step. When weights are less than 1, gradients shrink exponentially toward zero — by the time they reach early timesteps, the signal effectively disappears and the network can't learn connections between distant words.

**Memory bottleneck:** Every past token must be compressed into a single fixed-size hidden state vector. Compressing an entire 500-word paragraph into one vector loses most of the information.

---

### 2. How LSTMs Help with Memory (Gates)

LSTMs (Hochreiter & Schmidhuber, 1997) introduce a **cell state** — a separate "memory highway" with additive (not multiplicative) updates:

| Gate | Formula | Purpose |
|------|---------|---------|
| **Forget** | `f_t = σ(W_f·[h_{t-1}, x_t])` | What to erase from memory |
| **Input** | `i_t = σ(W_i·[h_{t-1}, x_t])` | What new info to write |
| **Output** | `o_t = σ(W_o·[h_{t-1}, x_t])` | What to read from memory |

Cell update: `C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t`

The additive cell update means gradients flow through without multiplication at each step — the vanishing problem is largely mitigated. The gates learn *when* to remember and *when* to forget, enabling selective long-term retention.

---

### 3. What Attention Solves in Sequence-to-Sequence Tasks

In seq2seq models (translation, summarization), the encoder must compress the full input into a single context vector for the decoder — a severe bottleneck for long inputs.

**Attention (Bahdanau et al., 2015)** provides a dynamic, weighted sum of ALL encoder outputs at each decoder step:

```
α_{t,s} = softmax(score(h_t, e_s))   for each encoder position s
context_t = Σ_s  α_{t,s} · e_s
```

The decoder learns to "look at" the relevant part of the input at each output step. Translating "Le chat" from "The cat" — the attention focuses on "cat" when generating "chat", not on the entire input equally.

This eliminates the bottleneck, adds interpretability (attention weights show what the model looks at), and dramatically improves long-sequence alignment.

---

### 4. Why Transformers Dominate Modern NLP and Generative AI

**"Attention Is All You Need" (Vaswani et al., 2017)** replaced recurrence entirely with self-attention:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

Every token simultaneously queries every other token — not sequentially, but in parallel.

**Why Transformers win over RNNs:**

| Property | RNN/LSTM | Transformer |
|----------|----------|-------------|
| Parallelism | ❌ Sequential | ✅ Fully parallel |
| Long-range context | ⚠ Degrades | ✅ Direct token-to-token |
| Training speed | Slow | Very fast (GPU-friendly) |
| Scale with data | Limited | Near-unlimited |
| Transfer learning | Difficult | Extremely effective |

**Connection to Generative AI:**

Every major foundation model is Transformer-based:
- **GPT-4, Claude, Gemini, LLaMA** — decoder-only Transformers trained on next-token prediction
- **BERT, RoBERTa** — encoder-only Transformers for understanding tasks
- **T5, BART** — encoder-decoder Transformers for generation tasks
- **Stable Diffusion** — uses Transformer-based UNet with CLIP text encoder
- **Sora, AudioLM** — Transformer architectures for video/audio generation

The Transformer's combination of parallelism, unlimited context, and favorable scaling laws has made it the universal architecture of the Generative AI era.

---

## References

- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR.
- Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
- TensorFlow Documentation: https://www.tensorflow.org/api_docs
- scikit-learn Documentation: https://scikit-learn.org/stable/
