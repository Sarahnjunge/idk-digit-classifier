# IDK Digit Classifier

A small digit classifier that can answer **"I don't know"**.

[Try the demo on Hugging Face](https://huggingface.co/spaces/sarahnjunge/idk-digit-reader): draw or upload a digit. The demo uses the stricter rules from the first version (see [Earlier exploration](#earlier-exploration)), so its answers differ from the results below. It often says "I don't know" to drawn digits.

It is trained on the digits 0 to 7 from scikit-learn's 8×8 digits dataset. The digits 8 and 9 are never used for training, so they stand in for inputs the model has not seen. The project tests whether the system can turn those away while still answering most of the digits it does know.

## How it works

1. A logistic regression model, with standardised pixel values, predicts a digit.
2. The system answers only if **both** checks pass:
   - the model's confidence is at or above a threshold, and
   - the image is close enough to its nearest training example.
3. Otherwise it abstains.

Both thresholds are chosen on a calibration set. From a fixed list of candidates, the pipeline keeps those where every answered known digit is correct and no more than 10% of 8s and 9s are accepted. It then picks the one that answers the most known digits.

| Split | Known digits (0 to 7) | Held-out digits (8 and 9) | Used for |
|---|---|---|---|
| Training | 865 | 0 | Fitting the model and the distance check |
| Calibration | 289 | 177 | Choosing thresholds |
| Test | 289 | 177 | Reporting results |

## Results

With the default seed (42), the selected thresholds are 0.70 for confidence and 4.5 for distance.

| Test measure | Seed 42 | Seeds 0 to 19 |
|---|---|---|
| Known digits answered | 82.4% | 78.5% to 89.6% |
| Accuracy on answered known digits | 100% | 99.6% to 100% |
| 8s and 9s wrongly accepted | 11.3% | 3.4% to 16.9% |

The accuracy figure covers known digits only. An accepted 8 or 9 is always a wrong answer.

**The 10% limit does not hold reliably on new data.** It applies to the calibration set. On the test set, seed 42 and 7 of the seeds from 0 to 19 went over it.

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/Sarahnjunge/idk-digit-classifier.git
cd idk-digit-classifier
git checkout build-reproducible-pipeline
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
idk-run
pytest
```

`idk-run` trains, calibrates and evaluates the system, then writes:

- `artifacts/model.joblib`: the model, distance check and thresholds
- `reports/evaluation.json`: metrics, split sizes, seed and library versions

Options: `--random-state`, `--artifact-dir` and `--report-dir`.

## Using a saved model

```python
from idk_classifier.artifacts import load_artifacts
from idk_classifier.data import load_dataset
from idk_classifier.distance import calculate_distances

saved = load_artifacts("artifacts/model.joblib")
X, _ = load_dataset()
images = X[:5]  # shape (n, 64), pixel values 0 to 16

probabilities = saved["model"].predict_proba(images)
guesses = saved["model"].classes_[probabilities.argmax(axis=1)]
distances = calculate_distances(saved["model"], saved["distance_model"], images)
accepted = (
    (probabilities.max(axis=1) >= saved["confidence_threshold"])
    & (distances <= saved["distance_threshold"])
)

print([int(g) if ok else "I don't know" for g, ok in zip(guesses, accepted)])
```

Only load model files you trust, because loading a joblib file can run code.

## Limitations

- The data is a small, clean benchmark. The system has not been tested on photographs or other real-world input.
- "Unknown" has only been measured with 8s and 9s, and calibration uses those same two digits. Performance on other unfamiliar inputs may differ.
- Do not use it for high-stakes decisions.

## Earlier exploration

`Make_AI_say_I_Don't_know.ipynb` is the first version of this idea. It uses a confidence threshold of 0.99 and a different distance rule, so its numbers differ from those above.
