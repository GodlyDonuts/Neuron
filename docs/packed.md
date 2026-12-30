# The 4-bit scan

[Neuron](../README.md) · [Python](../neuron/packed/model.py) · [C99](../scripts/packed.c) · [Raw results](../results/packed/test.json)

The 50-view scan makes 499 updates and correctly classifies 9,539 of the 10,000 official MNIST test digits. Its 64-view counterpart uses the same weights and a different view mask. It makes 140 additional updates for a net gain of 21 correct predictions.

| Checkpoint | Views | Updates | Bytes | Errors | Accuracy |
| :-- | --: | --: | --: | --: | --: |
| [4-bit · default](../models/packed/scan_4b_50v.ns) | 50 | 499 | 420 | 461 | **95.39%** |
| [4-bit](../models/packed/scan_4b_64v.ns) | 64 | 639 | 420 | 440 | 95.60% |
| [3-bit](../models/packed/scan_3b_96v.ns) | 96 | 959 | 322 | 435 | 95.65% |
| [3-bit](../models/packed/scan_3b_189v.ns) | 189 | 1,889 | 322 | 418 | 95.82% |
| [2-bit](../models/packed/scan_2b_189v.ns) | 189 | 1,889 | 224 | 538 | 94.62% |

## From 500 scores to one state

The clock takes a fixed subset of the [original scan's 189 views](single.md#where-the-computation-goes), each a shift and shear of the pixel coordinates. Within a view, ten successive permutations of one weight vector correspond to digits 9 through 0. For each permutation, add the weights over a wrapped 3 × 3 neighborhood. The resulting coefficient vector $F_i$ defines a score $Q_i=F_i^\top x$ on the 784 grayscale pixel bytes. Adding a common constant to every score would have no effect.

With $N$ candidates, start at $h_0=0$. For $i=1,\ldots,N-1$ update the same integer state.

$$
h_i=\max\left(0,h_{i-1}+N(Q_{i-1}-Q_i)+1\right)
$$

The input to each update is $(F_{i-1}-F_i)^\top x$. The clock supplies the signed coefficients. The neuron need only carry $h$ between steps.

**Why the last digit works.** Let $j$ be the first index attaining the highest score through step $i$. The invariant is

$$
h_i=N(Q_j-Q_i)+(i-j).
$$

It holds at zero. If the next candidate ties or loses, the update changes the score gap and increments the age by one. If the candidate wins, its integer score exceeds the old record by at least one. The negative term has magnitude at least $N$ and the new age is at most $N-1$, so the ReLU sets the state to zero. This also proves that ties favor the earlier candidate.

At the end of every complete view, $i$ ends in 9. Since $N$ is a multiple of ten, $h_i\bmod 10=9-(j\bmod 10)$. This is the digit assigned to the winning phase. The first candidate initializes the invariant for free, leaving 499 updates for 500 candidates.

## What fits in 420 bytes

| Field | Size | Encoding |
| :-- | --: | :-- |
| Header | 4 B | ASCII `NS1` followed by the bit width |
| View mask | 24 B | 189 flags in schedule order, low bit first, with three zero padding bits |
| Shared weights | 392 B | 784 unsigned values, two per byte, low nibble first |

The model stores the learned mask as well as the quantized weights. Both affect the prediction. The executable, fixed routing rules, input and workspace are separate. The C version uses three 784-element signed 16-bit buffers for the two neighboring coefficient rows and their difference, totaling 4,704 bytes shared across a batch. It keeps one signed 32-bit recurrent state per image and uses a 64-bit temporary for the update. The NumPy implementation caches coefficient matrices for speed. The demo also records view history for replay.

The 50-view scan performs 391,216 pixel-weight products after constructing the difference rows. The original [8-bit scan](single.md) uses one raw permutation per tick. A packed update does more routing work. Comparing activation counts alone cannot establish a speedup or energy savings.

### State bound

Every $F_i$ has the same sum. Let $L$ be the largest L1 distance of any row from the constant vector with that common mean. Centering the pixels at 127.5 leaves all score differences unchanged and bounds each difference by $255L$. The invariant therefore bounds the state by $\lfloor255NL\rfloor+N-1$. For the default checkpoint this is 780,836,844. All five bounds fit signed 32-bit integers. The evaluator recomputes the bound and checks every update.

## How the checkpoints were selected

The [source checkpoint](../models/single/scan.n1) was fitted on the 60,000 MNIST training images. The [calibration code](../neuron/packed/fit.py) uses 8,000 of those images, shuffled with seed 300. It estimates covariance from routed, locally summed pixels. Quantization minimizes the resulting weighted squared response error using discrete coordinate updates from five initializations. Greedy selection adds views that improve the true digit's margin over competing digits. At inference, selected views run in their original clock order.

An additional 8,000 training images helped compare settings. Both subsets were seen during original training. All five packed configurations were fixed before scoring those variants on the official test set. The original scan's test accuracy was already known. These are exploratory comparisons on a shared benchmark.

## Rebuild and check

Run from the repository root after the [initial setup](../README.md#reproduce-the-result). The first command downloads the training split if necessary and writes to `runs/packed/`. It leaves the shipped checkpoints untouched.

```sh
python -m neuron.packed.fit
python -m neuron.packed.evaluate --models runs/packed --check
python -m neuron.packed.evaluate --check --c
python -m neuron.packed.build_demo --standalone dist/neuron.html
```

The calibrator checks the original scan's file hash. To retrain the source model, see the [original training recipe](single.md#how-the-weights-were-learned). Different numerical environments can change quantization decisions. Use the shipped files for an exact replay. The C check needs a C99 compiler named `cc`. The demo builder packages both 4-bit files and ten training examples into a portable HTML file.

For the full test suite, including training checks, install PyTorch and pytest via the training requirements. Node.js and a C compiler enable cross-implementation checks.

```sh
python -m pip install -r requirements-train.txt
python -m pytest -q
```
