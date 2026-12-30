# Neuron

**One recurrent ReLU recognizes 95.39% of MNIST digits with a 420-byte checkpoint.** It reuses 784 four-bit weights for 499 updates. One signed 32-bit integer carries the state from one update to the next. Its last decimal digit gives the answer.

[4-bit checkpoint](models/packed/scan_4b_50v.ns) · [C implementation](scripts/packed.c) · [How it works](docs/packed.md) · [Test results](results/packed/test.json)

![Offline demo showing a handwritten 4. The prediction briefly changes to 9 before returning to 4.](docs/scan.png)

## Try it offline

Clone or download the repository and open [demo/index.html](demo/index.html) in a browser. Draw a digit or press **Replay** on the opening 4. The model reads it as a 9 at view 6 and returns to 4 at view 9. The final state is 42,086,684.

The demo runs locally and includes both 4-bit models. The **50-view** model takes the fewest updates of the packed models that cleared 95%. Switching to **64 views** gets 21 more test images right for the same checkpoint size.

| 4-bit model | ReLU updates | Checkpoint | Correct out of 10,000 | Test accuracy |
| :-- | --: | --: | --: | --: |
| [50 views · default](models/packed/scan_4b_50v.ns) | **499** | 420 B | 9,539 | **95.39%** |
| [64 views](models/packed/scan_4b_64v.ns) | 639 | 420 B | 9,560 | 95.60% |

## How one neuron picks a digit

The scan tries 50 shifts and slants of the same image. Each view uses ten arrangements of the weights, one for each digit in descending order. That gives 500 candidate scores. The clock follows the same schedule for every image.

Each update compares two adjacent candidates. A new best score resets the state to zero. Otherwise the state tracks the gap to the best score and how long ago it won. After 499 updates, the elapsed count identifies the winning digit.

```python
h = 0
for delta in differences:  # previous score minus current score
    h = max(0, h + 500 * delta + 1)
digit = h % 10
```

The [C implementation](scripts/packed.c) computes each difference directly from the pixels. The neuron runs repeatedly, with fixed routing and a signed linear input at each step. The 420 bytes cover the weights, view mask and header. Code, input pixels and working memory are separate. The [derivation and cost breakdown](docs/packed.md) explain the time and memory tradeoff.

## Reproduce the result

Use Python 3.11 or newer from the repository root. The evaluator downloads the official MNIST test split into `data/` on first use and checks its SHA-256 hashes.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m neuron.packed.evaluate --check
```

The check covers all five packed checkpoints. It compares every recurrent prediction with a direct search over candidate scores, then verifies the checkpoint hashes, prediction hashes and reported counts. Add `--c` to compare the C99 implementation on all 10,000 images.

```sh
python -m neuron.predict digit.png
python -m neuron.predict digit.png --model models/packed/scan_4b_64v.ns
```

The image command crops, scales and centers a drawing. Use `--mnist` to preserve a native 28 × 28 white-on-black digit. The reported scores use the original test pixels. Your sketches may behave differently.

## Further experiments

- [Packed scans](docs/packed.md) compare 2-, 3- and 4-bit weights and include instructions for rebuilding the checkpoints.
- [Original single-neuron experiments](docs/single.md) range from 60.39% with a single activation to 96.09% with 34,020 recurrent updates.
- [Ten-output classifiers](docs/classifiers.md) include a raw-pixel linear baseline and a 99.60% classifier using handcrafted edge features and quadratic scores.
