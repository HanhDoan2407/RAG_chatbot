"""RAG evaluation: run the document's built-in Q&A suite (sections 20-21).

Each case checks that the answer contains key phrases from the expected
answer. Run:
    .venv/bin/python eval.py
"""
from rag import RAGChatbot

# (question, [required key phrases, all case-insensitive])
CASES = [
    ("What is the difference between classification and regression?",
     ["categor", "numeric"]),
    ("Why is logistic regression used for classification despite its name?",
     ["probabilit", "sigmoid", "threshold"]),
    ("What does a positive logistic regression coefficient mean?",
     ["log-odds", "increase"]),
    ("Why should features usually be scaled before KNN?",
     ["dominate", "distance", "scale"]),
    ("What is the main difference between a decision tree and a random forest?",
     ["tree", "bootstrap"]),
    ("What is the purpose of the kernel trick in SVM?",
     ["nonlinear", "boundar"]),
    ("Which Naive Bayes variant is commonly used for word-count data?",
     ["multinomial"]),
    ("Why can a model with high accuracy be useless for fraud detection?",
     ["rare", "accuracy", "no fraud"]),
    ("Define precision and recall.",
     ["tp", "fp", "fn"]),
    ("What is the difference between macro and weighted F1?",
     ["equal weight", "support"]),
    ("Why must preprocessing be fitted only on training data?",
     ["leakage", "validation", "test"]),
    ("When should resampling for class imbalance occur?",
     ["training", "fold"]),
    ("What does a low classification threshold generally do to recall?",
     ["increase", "recall", "precision"]),
    ("Does feature importance prove that a feature causes the target?",
     ["no", "caus"]),
    ("What is the difference between overfitting and underfitting?",
     ["overfitting", "underfitting", "noise"]),
    ("A dataset has 98 percent legitimate and 2 percent fraudulent transactions. A model predicts every transaction as legitimate. What accuracy does it achieve and why is it misleading?",
     ["98", "no fraud", "minority"]),
    ("A bank needs an interpretable baseline that estimates default probabilities. Which method is a reasonable starting point, and how should its threshold be selected?",
     ["logistic regression", "validation", "threshold"]),
    ("A dataset has features measured in euros, years, and percentages. Which of KNN and decision trees is more sensitive to feature scaling, and why?",
     ["knn", "distance", "scal"]),
    ("A text classifier uses word counts. Which Naive Bayes variant is appropriate, and what assumption should be remembered?",
     ["multinomial", "independent"]),
    ("A random forest has excellent training performance but weak validation performance. Name two possible responses.",
     ["depth", "cross-validation"]),
    ("A medical screening model has a high cost for false negatives. Which metric deserves attention and what threshold change may help?",
     ["recall", "threshold", "precision"]),
    ("A company wants to predict churn for entirely new customers but multiple records per customer exist. What split issue should it consider?",
     ["group", "same customer", "split"]),
    ("A classifier ranks positive cases well but its predicted probabilities are systematically too high. Which property is weak?",
     ["calibration"]),
    ("A gradient-boosting model identifies tenure as highly important. Can the company conclude that increasing tenure causes lower churn?",
     ["no", "causal"]),
    ("Why should a final test set not be repeatedly used to select hyperparameters?",
     ["leak", "optimistic"]),
]


def main():
    bot = RAGChatbot()
    passed = 0
    for i, (q, keys) in enumerate(CASES, 1):
        answer, sources = bot.answer(q)
        a = answer.lower()
        ok = all(k in a for k in keys)
        passed += ok
        status = "PASS" if ok else "FAIL"
        missing = [k for k in keys if k not in a]
        print(f"[{status}] Q{i}: {q[:80]}")
        if not ok:
            print(f"       missing keys: {missing}")
            print(f"       answer: {answer[:200]}")
        print(f"       sources: {', '.join(sources)}")
    print(f"\n{passed}/{len(CASES)} passed")


if __name__ == "__main__":
    main()
