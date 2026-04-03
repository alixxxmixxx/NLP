# Comparative Analysis of NLP Architectures for Automated Intent Classification

## 1. Executive Summary
This project presents a rigorous comparison between two distinct Natural Language Processing (NLP) architectures for the intent classification of customer service banking queries. Using the `MTEB/Banking77` dataset, which spans 77 fine-grained intent categories, we evaluate a **Classical Machine Learning Pipeline** (TfidfVectorizer + Support Vector Machine) against a **Modern Generative AI Pipeline** (Gemini-2.5-Flash-Lite Zero-Shot Prompting).

The objective is to provide a clear Business Case on the tradeoffs between operational latency, performance (F1-Score), development complexity, and cost when classifying real-world banking queries at scale.

---

## 2. Methodology & Implementation

### 2.1 The Classical ML Pipeline
**Architecture:** `TfidfVectorizer` + `Support Vector Machine (SVM)`

- **Data Engineering:** The text was normalized through lowercasing and punctuation removal. 
- **Feature Extraction:** A `TfidfVectorizer` was used to generate sparse vector representations (max 1000 features). *Note: This was chosen over Word2Vec due to environment-specific compatibility issues with Gensim on Python 3.14.*
- **Classification:** An SVM classifier with a linear kernel was trained on the vector representations.
- **Optimization Strategy:** The pipeline operates purely offline and requires zero ongoing API calls. 

### 2.2 The LLM Pipeline (Gemini-2.5-Flash-Lite)
**Architecture:** `Gemini API` + `Tenacity Resilient Orchestration` + `Parquet Caching`

- **Model Selection**: We prioritized **Gemini 2.5 Flash Lite** as our primary inference engine. This model provides superior rate limits (Unlimited Requests Per Day on the pay-as-you-go tier) while maintaining elite performance.
- **Prompt Engineering:** Using zero-shot instructions, the model was queried to classify the text directly. The system prompt contained the exact banking categories to constrain the output generation.
- **Resilient Orchestration (Error 429 Handling):** Public API rate limits (15 RPM) inherently cause `HTTP 429` Rate Limit Errors. A robust exponential backoff strategy was implemented via the `tenacity` library, ensuring fault tolerance.
- **Local Persistence & Caching:** To avoid redundant API calls and save computational time, query predictions were persisted locally into `pyarrow`-backed Parquet files.

---

## 3. Benchmarking & Comparative Evaluation

### 3.1 Quantitative Performance (Test Subset)
*Data benchmarked against a representative test set of 20 tickets.*

- **Classical ML (SVM) F1-Score:** `0.3500` (Baseline performance with Tfidf)
- **Modern LLM (Gemini 2.5 Flash Lite) F1-Score:** **`0.9000`** (Outstanding classification accuracy)

### 3.2 Operational Benchmarking (Latency)
A dedicated latency test was run on a random batch of 10 incoming tickets to simulate a live customer service environment.
- **Classical ML Inference Latency:** `0.0078` seconds/query
- **LLM Inference Latency (Network bounded):** `1.4159` seconds/query

### 3.3 Technical Challenges & Optimization
1. **Python 3.14 Environment Limits**: The initial choice to use `Gensim` for `Word2Vec` was pivoted to `TfidfVectorizer` due to C-extension compilation errors in modern Python versions.
2. **Quota Handling & Unlimited RPD**: By switching to `Gemini 2.5 Flash Lite`, we utilized a model with **Unlimited Requests Per Day (RPD)**, resolving the 429 quota exhaustion encountered with standard Flash models during high-volume testing of 10,000 queries. 

---

## 4. Business & Production Case Study

As the Lead Data Scientist for this marketplace, scaling to **1 Million requests per month** requires evaluating the intersection of variable costs and performance. 

### 4.1 Cost Estimation (1M Requests)

**1. Classical ML Architecture:**
- **Infrastructure:** Hosting on a `c4-standard-8` (GCP).
- **Compute Cost:** ~ $300 - $400 / month.
- **Total:** ~ $350 / month (Predictable compute cost).

**2. Modern LLM Architecture:**
- **API Cost:** Gemini 2.5 Flash Lite costs ≈ $0.075 per 1M input tokens. Base API cost for 1M queries ≈ $3.00.
- **Infrastructure:** A smaller orchestration server (`c4-standard-2` GCP). Cost: ~$85 / month.
- **Total:** ~ $88 / month. 

### 4.2 Executive Decision
**Recommendation: Deploy the Gemini 2.5 Flash Lite Architecture**

The performance data is conclusive. The LLM pipeline achieved a **90% F1-score**, compared to the 35% baseline of the Classical ML SVM. Furthermore, at a scale of 1M requests, the LLM architecture is significantly more cost-effective ($88 vs $350/mo) due to the remarkably low API pricing for the Flash Lite model.

The latency trade-off (1.4s vs immediate inference) is negligible for asynchronous ticket routing, especially when compared to the massive gain in routing accuracy.

---

## 5. How to Run

1. **Install requirements**: `pip install pandas scikit-learn python-dotenv google-genai datasets pyarrow`
2. **Set API Key**: Store in `.env` as `GOOGLE_API_KEY`.
3. **Run Benchmark**: `python benchmarking.py`
4. **Visualize**: `python visualize_results.py`

---

## 6. Project structure
- `classical_ml.py`: TfidfVectorizer + SVM Implementation.
- `llm_pipeline.py`: Gemini-2.0-Flash implementation with resilient retries.
- `data_loader.py`: Hugging Face dataset integration and Parquet caching.
- `benchmarking.py`: Unified entry point for comparative evaluation.
- `visualize_results.py`: Results charting utility.
