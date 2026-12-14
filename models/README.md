The trained email and URL classifiers loaded by `app.py` through `predict.py`.

The URL model accepts the original URL string as its text feature, matching `train.py`. It does not use derived metadata fields as model inputs.

These model files were serialized with scikit-learn 1.10.0; keep the version in `requirements.txt` aligned when deploying or loading them.
