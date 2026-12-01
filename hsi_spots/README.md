# HSI spot detection (PCA + SVM)

    data/clean/c01.hdr                  (+ data file, no mask)
    data/<contaminant>/a01.hdr          (+ data file)
    data/<contaminant>/a01_mask.png     white = spot, black = elsewhere

Mask must be the same width and height as the image.
One contaminant type per image. Repeat shots of one sample: a01__1, a01__2.

    pip install -r requirements.txt
    python train.py
    python predict.py test/image.hdr

## Docker

    docker compose build
    docker compose run --rm hsi python train.py
    docker compose run --rm hsi python predict.py test/image.hdr

Model and spot maps are saved to out/.
