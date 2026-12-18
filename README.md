# AI-Powered Intelligent Customer Support System

Automatically understands customer complaints, classifies them, predicts priority, and recommends solutions.

## Approach
1. **Preprocessing** (`preprocess.py`): lowercasing, removing URLs, emails, punctuation and digits, stop-word removal. Negations like "not", "never", "cannot" are kept because they change the meaning of a complaint. Duplicates and missing rows are dropped.
2. **Classification** (`train.py`): TF-IDF (unigrams and bigrams) with Logistic Regression predicts the complaint category.
3. **Priority prediction** (`train.py`): a second TF-IDF + Logistic Regression model predicts High / Medium / Low. `class_weight="balanced"` handles uneven class sizes.
4. **Recommendation** (`predict.py`): a small knowledge base of solutions per category. The solutions in the predicted category are ranked by cosine similarity to the complaint text, and the top 2 are returned.
5. **Interface** (`app.py`): Streamlit UI with single-complaint analysis and batch CSV upload.

## How to run
```bash
pip install -r requirements.txt
python generate_data.py
python train.py
python predict.py            # command-line demo
python -m streamlit run app.py
```

## Project structure
- `generate_data.py` creates the labelled dataset `complaints.csv`
- `preprocess.py` text cleaning
- `train.py` trains and saves both models
- `predict.py` prediction and recommendation engine
- `app.py` web interface
- `test_samples.py` checks predictions on unseen sentences

## Results
Both models score 1.00 on the held-out split. This is because the dataset is synthetic and template-based, so it should not be read as real-world accuracy.

## Limitations
- Data is synthetic; real complaints have more varied wording.
- Priority is learned mostly from keywords, not from sentiment or customer context.
- The knowledge base is small and hand-written.

## Future work
- Train on a real complaint dataset.
- Use a transformer model (e.g. DistilBERT) for better language understanding.
- Add sentiment, customer tier, and repeat-complaint features to priority prediction.
- Expand the knowledge base and use semantic embeddings for recommendation.