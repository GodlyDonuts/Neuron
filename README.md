# Neuron

## Part 2 · One neuron total

**96.09% on MNIST with one recurrent ReLU, 784 byte-sized weights and one integer of state.** The cell reads different arrangements of the raw pixels over time. When a stronger response arrives, it resets. The time since that reset gives the digit.

| One-neuron experiment | Activations per image | Test accuracy |
| --- | ---: | ---: |
| One weighted sum and a scaled tanh | 1 | 60.39% |
| Count since reset | 9 | 88.42% |
| Scan with on/off connections, 114-byte file | 34,020 | 92.27% |
| Scan with 8-bit weights, 800-byte file | 34,020 | **96.09%** |

The last three reuse one physical unit. Unrolling the scan takes 34,020 successive activations. The first row is the strict one-activation result. Each row is a separate model.

[Open the drawing demo locally](demo/single.html) and press **Replay** on the opening 5. The guess changes from 3 to 5 at view 69. Try moving the digit to a larger canvas to see the same cell report its location too. [Read the algorithm, proof, costs and reproduction steps](SINGLE.md) or inspect the [literal C implementation](scripts/neuron.c).

## Part 1 · Zero hidden neurons

**99.60% test accuracy with zero learned hidden neurons.** The best model got 9,960 of 10,000 MNIST digits right using fixed edge measurements and ten quadratic scores. A 3.06 KiB model reached 99.23%. For the strictest interpretation of the challenge, a single affine map from 784 grayscale pixels to 10 scores reached 92.48%.

[Open the offline drawing demo](demo/index.html) locally to compare three models on the same sketch. No server, account, or Python installation is needed. The ten quick examples come from the training set. Expand the error gallery to inspect every edge-pair mistake on the official test set. Selecting a mistake loads the original test pixels, so you can compare classifiers on exactly the same input.

## Results

All four checkpoints were retrained on 60,000 training images and evaluated with the same NumPy code on the 10,000 official test images. Each prediction uses one image and one model.

| Checkpoint | What each output reads | Learned coefficients | File size | Test accuracy | Errors |
| --- | --- | ---: | ---: | ---: | ---: |
| [edges](models/edges.npz) | 288 edge measurements and their products | 419,050 | 780.69 KiB | **99.60%** | 40 |
| [compact](models/compact.npz) | 128 edge measurements | 1,290 | 3.06 KiB | **99.23%** | 77 |
| [pixels](models/pixels.npz) | 784 pixels and their products | 3,085,050 | 5.53 MiB | **99.05%** | 95 |
| [linear](models/linear.npz) | 784 raw pixels | 7,850 | 29.38 KiB | **92.48%** | 752 |

Use **edges** for accuracy, **compact** for a small model, **pixels** for a nonlinear score directly on raw pixels, or **linear** for a conventional network with no intermediate layer. The browser includes edges, compact and linear. The larger pixel-pair model is available in Python.

The most frequent mistake for **edges** was reading a 9 as a 4, which happened five times. [Full results](results/test.json) include file checksums, a hash of the 10,000 predictions, per-digit recall and confusion matrices. Rows are true digits and columns are predictions.

## What counts as a hidden neuron?

A hidden neuron is a learned intermediate unit that feeds a later layer. Here every fitted coefficient belongs to an output score. The hidden count is zero, the smallest possible count. That says nothing about the amount of arithmetic or storage. The table counts all stored score coefficients, including biases and zero-valued coefficients.

- **Linear** uses only `(pixels / 255) @ weight + bias` after flattening. The file contains a 784 × 10 matrix and 10 biases. There is no feature extractor, hidden activation or second layer.
- **Pixels** adds one coefficient for every unordered pair of raw pixels, including squares. This is a second-order polynomial classifier. It needs far more coefficients than a conventional linear model.
- **Compact and edges** use handcrafted histograms of oriented gradients. They center the ink, correct part of the slant, take horizontal and vertical differences, and pool soft votes into spatial cells. The grid, angles and normalization are fixed before fitting. This is nonlinear preprocessing. If only a plain pixel-to-output matrix is allowed, use **linear**.

For measurements $x$ and digit $c$, the prediction is the digit with the largest score

$$
s_c(x) = b_c + \sum_i w_{ic} x_i + \sum_{i\le j} q_{ijc} x_i x_j .
$$

The last sum is absent in linear and compact. The quadratic variants store the upper triangle once, with the two off-diagonal contributions combined. The compact model and all pair coefficients use float16 on disk. All other coefficients use float32. NumPy inference uses float32 throughout. The official test metrics use the exported files. There are no support vectors, learned feature maps, test-time augmentations or model ensembles.

## Predict a digit

Run from the project root with Python 3.11 or newer. The NumPy API and evaluator require only NumPy. The image-file command also uses Pillow.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m neuron.predict digit.png
```

Use a single contrasting digit on a plain background. The command crops, resizes and centers the ink. Add `--mnist` to keep a 28 × 28 light-on-dark image unchanged or `--model models/compact.npz` to select a different model.

```python
from neuron.data import load_mnist
from neuron import Model

images, labels = load_mnist(test=True)
model = Model.load("models/edges.npz")
print(model.predict(images[:10]))
print(labels[:10])
```

`predict` accepts one 28 × 28 image or a batch with shape `(N, 28, 28)`. Use light strokes on a dark background, uint8 in [0, 255] or floats in [0, 1]. `scores` returns ten unnormalized scores per image. MNIST accuracy only measures recognition of centered grayscale digits. It does not measure performance on phone photos, multiple digits, or arbitrary sketches. Softmax values in the demo can be overconfident.

## Verify or retrain

```sh
python -m neuron.evaluate --check
python -m pip install -r requirements-train.txt
python -m pytest -q
python -m neuron.train linear compact pixels edges --fold 0
python -m neuron.train linear compact pixels edges --final
python -m neuron.evaluate runs/linear.npz runs/compact.npz runs/pixels.npz runs/edges.npz
```

The [data loader](neuron/data.py) downloads only the requested MNIST split from the [Google-hosted mirror](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) into `data/` and verifies SHA-256 before parsing IDX. For offline use, put the four original gzip files there first. The dataset is excluded from version control.

Training uses PyTorch on CUDA if available and otherwise on CPU. Run one name at a time to shorten experiments. Only `--final` uses all 60,000 examples. Outputs default to `runs/`, leaving the shipped checkpoints intact. The tests check the raw affine equation, quadratic gradients against autograd, exported weights, the data split and image preprocessing. If Node.js is available, they also compare the browser and NumPy scores.

## Experiment details

- A seeded NumPy permutation (314159) partitions the training split into ten groups of 6,000. Each validation fit uses nine groups and holds one out. Fold 0 was used for development. The leading edge models were also compared on folds 1 and 2. The official test split stayed separate from tuning. Reloading the four fold-0 exports on CPU gave 5,544 correct for linear, 5,940 for pixels, 5,946 for compact and 5,980 for edges out of 6,000.
- [Training recipes](neuron/train.py) specify learning rates, augmentations and the epoch budgets. Training starts with zero weights and seed 222. It minimizes cross-entropy with Nesterov momentum and cosine learning-rate decay, and uses random affine and smooth elastic distortions. The centering offset and input scaling are folded into the output coefficients at export.
- Final training used one NVIDIA Tesla V100 on Newton, PyTorch 2.10.0 with CUDA 12.6 and NumPy 2.3.5. Different devices and library versions can change the last digits. Re-evaluate the supplied checkpoints to verify the reported numbers directly.

### Why the 6 × 6 grid?

These are development results from the edge-pair experiments before rounding the pair coefficients. Each row combines three fits with disjoint validation groups of 6,000 examples each. The training subsets overlap, so small differences do not establish a reliable ranking.

| Grid | Direction bins | Coefficients | Errors in folds 0, 1, 2 | Accuracy across 18,000 predictions |
| --- | ---: | ---: | --- | ---: |
| 5 × 5 | 8 | 203,010 | 23, 24, 26 | 99.594% |
| **6 × 6** | **8** | **419,050** | **20, 23, 23** | **99.633%** |
| 7 × 7 | 8 | 774,210 | 21, 24, 23 | 99.622% |
| 6 × 6 | 12 | 939,610 | 21, 24, 20 | 99.639% |
| 9 × 9 | 8 | 2,109,250 | 20, 21, 22 | 99.650% |

The selected model uses 288 edge measurements. It made three more errors than the largest model while using 80% fewer coefficients. For a tighter storage budget, the compact model uses a 4 × 4 grid with eight directions, no products and just 1,290 coefficients.

[Validation runs](results/validation.csv) record 47 development fits, including the grid comparison, compact models and raw pixel-pair experiments. Settings such as the angular vote exponent and training duration vary across rows, so this compares complete recipes. Each row reports the last epoch. Accuracy is a fraction and NLL is the mean negative log likelihood in nats. The CSV's `affine` and `elastic` columns describe training distortions. The ten outputs are the only learned part in every run.

The JavaScript implementation matched NumPy on every official test image for all three demo models. To produce a single offline HTML file, run `python -m neuron.build_demo --standalone dist/neuron.html`. The builder verifies model hashes before copying the weights. If you replace any checkpoint, first regenerate the report with `python -m neuron.evaluate --json results/test.json`.
