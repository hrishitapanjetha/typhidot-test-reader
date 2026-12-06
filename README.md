# Typhidot Test Reader

Streamlit app that reads photographs of Typhidot (typhoid IgG/IgM) test kits: finds the result window, decides Positive or Negative with an ensemble of six image models (3 EfficientNet-B0 and 3 ResNet-18), reads the specimen ID (barcode + handwriting) and marks anything uncertain as Review. It does not check for a missing control line.

Research prototype. Every result must be confirmed by trained laboratory staff.

## Run locally

    pip install -r requirements.txt
    ./run_app.sh

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. share.streamlit.io -> New app -> pick the repo, branch `main`, main file `app.py`.
3. Advanced settings -> Python 3.12.

`requirements.txt` installs CPU-only PyTorch; `packages.txt` installs the system libraries for the barcode reader and OpenCV.
The free tier has about 1 GB of RAM. If the app restarts while loading models, move to a larger host.

## Validation (locked test, 189 photographs never used for training)

- 16.9% sent to Review.
- Called Positive: 73 of 74 correct (98.6%, 95% CI 92.7 to 99.8).
- Called Negative: 78 of 83 correct (94.0%, 95% CI 86.7 to 97.4). 5 of 94 Positives (5.3%) were called Negative.
- Results are against the laboratory's labels and the sample is small. Research prototype, not a clinical validation.
