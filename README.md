# Typhidot Test Reader

Streamlit app that reads photographs of Typhidot (typhoid IgG/IgM) test kits: finds the result window, decides Positive or Negative with an ensemble of three EfficientNet-B0 image models, reads the specimen ID (barcode + handwriting) and marks anything uncertain as Review. It does not check for a missing control line.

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

- 13.8% sent to Review.
- Called Positive: 74 of 77 correct (96.1%, 95% CI 89.2 to 98.7).
- Called Negative: 81 of 86 correct (94.2%, 95% CI 87.1 to 97.5). 5 of 94 Positives (5.3%) were called Negative.
- Results are against the laboratory's labels and the sample is small. Research prototype, not a clinical validation.
