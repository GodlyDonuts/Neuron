# Original single-neuron experiments

[Neuron](../README.md) · [4-bit scan](packed.md) · [Ten-output classifiers](classifiers.md)

The strongest model read **9,609 of 10,000** MNIST test digits correctly. It uses one recurrent rectified linear unit (ReLU), one vector of 784 unsigned bytes and one integer of state. A clock changes the input wiring. A reset records when the neuron found a stronger match.

[Try the offline demo](../demo/single.html) · [Read the scalar C implementation](../scripts/neuron.c) · [Inspect the results](../results/single/test.json)

## What counts as one?

There are two different budgets. One counts physical units and the other counts activations. A clocked unit can run many times. If the budget allows **one activation total**, the first row is the relevant result.

| Model | Learned coefficients | Activations | Correct / 10,000 | Accuracy | Bits about the label |
| --- | ---: | ---: | ---: | ---: | ---: |
| [One activation](../models/single/instant.npz) | 784 weights + bias | 1 | 6,039 | 60.39% | 1.520 |
| [Nine ticks](../models/single/reset.n1) | 784 weights + bias | 9 | 8,842 | 88.42% | 2.512 |
| [Switches](../models/single/switch.n1) | 784 bits | 34,020 | 9,227 | 92.27% | 2.741 |
| [Eight-bit scan](../models/single/scan.n1) | 784 bytes | 34,020 | 9,609 | **96.09%** | 2.987 |

Each row is a separate model. The last column estimates mutual information between the true digit and the predicted digit directly from the confusion matrix. Ten equally likely labels contain about 3.322 bits. This measures information about MNIST labels only. These are achieved results, with no claim of optimality.

A neuron allowed to emit just one binary value **once** can select at most two labels with a fixed decoder. Even a perfect choice between the two largest test classes would cover only 1,135 ones and 1,032 twos, or 21.67%. The first model uses a real-valued activation. The others use time.

## A 5 that starts as a 3

Open `demo/single.html` and press **Replay**. The opening image is MNIST training example zero. The scan reads it as 3 for 68 views, then as 5 from view 69 onward. A stronger match for the same digit arrives at view 72.

The final voltage is `11,379,620,314,179`. Divide by 18, discard the fraction, and take the last decimal digit of `632,201,128,565`. That gives **5**. In the demo, **Last reset** jumps to the decisive view and **Inspect tick** shows exactly what the contacts read.

Stopping the **same trained scan** after different numbers of views gives the following test results.

| Views completed | ReLU updates | Accuracy |
| ---: | ---: | ---: |
| 1 | 180 | 77.24% |
| 7 | 1,260 | 89.75% |
| 21 | 3,780 | 91.49% |
| 63 | 11,340 | 94.45% |
| 189 | 34,020 | 96.09% |

The scan changed its guess at least once on 2,786 test images. From first view to last, 1,974 mistakes became correct and 89 correct predictions became mistakes.

## How one scalar can remember a winner

Start with the [nine-tick model](../neuron/single/model.py). Each tick reads the raw pixels in another order. Its integer current is $a_t=b+w^\top x_t$. Start at $h_0=0$ and apply the same rule nine times.

$$
h_t=\max(0,h_{t-1}+10a_t+1), \qquad \hat{y}=h_9\bmod 10.
$$

Every surviving update adds one to the last digit. A reset clears it. Nine ticks give ten possible ages, from 0 to 9.

Why is there a useful training objective? Write $S_j=\sum_{t=1}^j a_t$ with $S_0=0$. Repeated substitution gives

$$
h_k=10S_k+k-\min_{0\le j\le k}(10S_j+j).
$$

For nine ticks, the small $+j$ term breaks ties in favor of the earliest minimum of the integer prefix sums. If that index is $j$, the digit is $9-j$. During training we can optimize the ten negative prefix sums, all tied to one vector. At inference the cell just updates its voltage. Each label in this version wins one region defined by linear inequalities, with a fixed tie convention.

### Let several writing styles win the same digit

The scan gives each digit **189 chances** to win. Each chance uses a different position or slant of the same input. For each arrangement, the neuron visits a 3 × 3 neighborhood one offset at a time. It first subtracts charge for nine ticks, then repeats the same nine raw pixel reads with positive polarity. At every tick $t$ it uses

$$
q_t=1+\sum_{i=0}^{783} w_i x_{P_t(i)},\qquad
h_t=\max(0,h_{t-1}+s_t G q_t+1).
$$

- $P_t$ is a clock-controlled permutation. The sign $s_t$ is shared by every contact and alternates in groups of nine ticks.
- Each $w_i$ is a nonnegative integer. The fixed 1 inside $q_t$ makes every charge strictly positive, even when the input is black. The outside 1 counts ticks.
- $G=306{,}180$ is fixed for both scans. It leaves enough space for the longest experiment, nine consecutive windows, and is divisible by 180. A normal digit uses 34,020 ticks.

Let $Q$ be the charge summed over the nine offsets for one arrangement. Suppose the state before the next arrangement is $GM+r$, where $M$ is the largest previous $Q$ and $r$ is the elapsed time since the last reset. The nine negative updates are monotone, so together they give $\max(0,GM+r-GQ+9)$. The positive updates add $GQ+9$.

- If $Q>M$, the negative sweep reaches zero. The new state is $GQ+9$.
- If $Q\le M$, the old maximum survives and the state becomes $GM+r+18$. Equal values keep the earlier winner.

The clock never accumulates enough elapsed ticks to carry into the maximum. After $n$ arrangements, if the first largest charge was at zero-based index $j$, the voltage is exactly

$$
h=GQ_j+18(n-1-j)+9.
$$

Within each view, phases run from digit 9 down to digit 0. At any complete view, $n$ is a multiple of ten. The prediction is therefore

$$
\boxed{\hat y=\lfloor h/18\rfloor\bmod 10}.
$$

This is one state variable with two logical pieces of information, the best charge and its age. There is no saved winner index, class table, second neuron or unbounded-precision number. The eight-bit model's worst-case voltage fits in 47 bits. C and Python use signed 64-bit integers. JavaScript handles these integers exactly.

### Where the computation goes

The clock supplies substantial structure. In [the routing code](../neuron/single/routes.py), the next phase takes coordinates $(x,y)$ to

$$
u=(x+20y)\bmod28,\qquad v=(y+11u)\bmod28.
$$

Starting at the identity, successive powers generate ten different arrangements. The scan also uses horizontal and vertical shifts in $\{0,-1,+1\}$, seven horizontal shears and three vertical shears, giving $3\times3\times7\times3=189$ views. The shear numerators run from −3 to 3 and −1 to 1, respectively, with divisor 5. The coordinates wrap at the edges. Every raw sweep is a permutation. The clock never reads a label or adapts to image content.

An unrolled eight-bit prediction uses **26,671,680 pixel-weight products** and 34,020 activations. This is a trade of time and fixed input routing for learned weights. Mathematically the result agrees with searching 1,890 tied linear responses. Several regions can now produce the same label. Only the single recurrent cell is required to execute the search.

The [C reference](../scripts/neuron.c) and `ClockNeuron.trace` run the literal recurrence. The batch evaluator and browser fuse the monotone half-sweeps and reuse their sums. These faster paths use temporary storage. The browser can replay individual ticks and records intermediate states for visualization. The deployed clock itself only needs the previous voltage, input source, shared weights, fixed arithmetic and clock.

The 800-byte file includes a 16-byte header. Its first four bytes identify the format, followed by eight routing bytes and a signed little-endian bias used by the nine-tick model. The switch version packs 784 decisions into 98 bytes, least significant bit first. Its 363 connected contacts add pixel values directly. The remaining 421 are silent. The full switch file is **114 bytes**. File sizes exclude the program, input image and runtime memory.

## A second task with no new weights

Can the voltage also report **where** the digit is? Place one MNIST digit on a 44 × 44 black canvas. Its 28 × 28 window starts at one of nine positions spaced eight pixels apart in a 3 × 3 grid. The neighboring windows overlap by 20 pixels. [The scene experiment](../neuron/single/scene.py) visits all nine windows in row-major order, carrying the voltage continuously. The chosen placement is used only to build the input and check the answer.

If a window takes $D$ ticks, the zero-based position is $8-\lfloor (h\bmod G)/D\rfloor$. Digit decoding stays unchanged. In the shorter run, each window gets 21 slants of the unshifted input. The longer run uses all 189 views at every window.

| Eight-bit neuron on synthetic scenes | Ticks | Digit correct | Position correct | Both correct |
| --- | ---: | ---: | ---: | ---: |
| 21 views per window | 34,020 | 89.78% | 97.18% | **89.57%** |
| 189 views per window | 306,180 | 94.83% | 98.11% | **94.61%** |
| 21 views, with jitter | 34,020 | 77.25% | 92.97% | 76.48% |
| 189 views, with jitter | 306,180 | 91.05% | 96.41% | 90.50% |

These are **90 possible digit–position pairs**. Each row uses the same 10,000 official digits with one random placement per digit, seed 793. Jitter adds an independent uniform offset from −1 to 1 pixel on each axis. We score the original grid cell. These are controlled synthetic scenes containing one digit, with no position training, clutter or additional objects. The results are separate from the standard MNIST benchmark.

## Limitations and checks

- On ordinary MNIST, the eight-bit scan's most frequent error was a 2 read as an 8, 21 times. Its weakest recall was 93.90% for 2. Test accuracy averaged 94.28% with a one-pixel shift and 81.63% with a two-pixel shift. Each distance averages four zero-filled cardinal directions. This is a material sensitivity to centering.
- Fixed arrangements and a clock are part of the algorithm. Routing choices, duration and the one-shot interval order were selected during development. A different count of neurons, such as counting each unrolled evaluation as a distinct unit, changes which results satisfy the constraint.
- [The test report](../results/single/test.json) includes model and prediction hashes, final-voltage hashes, confusion matrices, shifts, early exits and scene results. The literal C implementation agreed with Python on the predicted digit and final voltage for every official image on all three clocked models. JavaScript matched all four sets of predictions and all clocked voltages. The tests also compare the continuous scene computation to an independent maximum over windows.

## Run it

From the project root, use Python 3.11 or newer. Inference and auditing use NumPy. The drawing demo also runs locally without Python or a server.

```sh
python3 -m pip install -r requirements.txt
python3 -m neuron.predict digit.png --model models/single/scan.n1
python3 -m neuron.predict digit.png --model models/single/scan.n1 --views 21
python3 -m neuron.single.evaluate --check
python3 -m neuron.single.build_demo --standalone dist/neuron-single.html
```

The image command prepares a drawing by cropping, scaling and centering. Pass `--mnist` for an unchanged 28 × 28 light-on-dark image. The benchmarks read the original MNIST bytes directly. The [loader](../neuron/data.py) verifies each downloaded dataset file.

```python
from neuron.data import load_mnist
from neuron.single import ClockNeuron, locate
from neuron.single.scene import make_scenes

x, y = load_mnist()
cell = ClockNeuron.load("models/single/scan.n1")
print(cell.predict(x[0], views=1), cell.predict(x[0]), y[0])  # [3] [5] 5

# Reproduce the decision one raw tick at a time.
for current, voltage in cell.trace(x[0]):
    pass
print(voltage, int(cell.decode(voltage)))  # 11379620314179 5

scenes, locations = make_scenes(x[:10])
digits, positions = locate(cell, scenes, full=True)
print(digits, positions)
```

Optional checks use Node.js and a C99 compiler. Run the Python audit first to fetch the original test data. The C check performs all physical updates, so it can take several minutes.

```sh
node scripts/check_single.cjs
python3 scripts/check_single_c.py
cc -O3 -std=c99 scripts/neuron.c -o neuron-c
./neuron-c models/single/scan.n1 < digit.raw
```

The last command reads unsigned 784-byte grayscale images, row-major, with no header. Each line gives the predicted digit and final voltage.

## How the weights were learned

A fixed permutation with seed 314159 splits the training images into ten groups. Fold 0 was used for exploration. We compared candidates across three disjoint validation groups of 6,000, fitting on the remaining 54,000 each time. The fitting sets overlap. [Saved validation measurements](../results/single/validation.csv) show 60.44% for one activation, 88.13% for nine ticks, 91.86% for switches and 96.16% for the scan. A [wider schedule](../results/single/scan-schedules.csv) took 94,500 ticks and gained only 18 correct predictions out of 18,000 over the chosen 34,020-tick scan.

- [One activation](../neuron/single/instant.py) fits one projection using ridge initialization and a smooth approximation to interval accuracy. It computes $4.5+4.001\tanh(w^\top(x/255)+b)$ and rounds to one of ten slots. The fixed validation-selected order is `2618354097`, from slot 0 to slot 9.
- [Nine ticks](../neuron/single/fit.py) minimizes cross-entropy on the negative prefix sums with a quadratic penalty. The preconditioner uses the curvature at zero. The exported weights are signed bytes with a signed integer intercept.
- [The scan](../neuron/single/fit.py) starts with a centered view and optimizes a smooth maximum over possible alignments for each phase. All responses use the same 784 coefficients. The ten phase values exist during training only. Every arrangement reads the same total amount of ink, so a common offset to all weights adds the same charge to every candidate in a window. This allows unsigned 8-bit export after scaling and rounding. Across different windows, ink totals can differ.
- The switch model starts by thresholding that vector at its mean. At each of 300 steps, it flips the available bit with the smallest estimated first-order change in loss, blocks that bit for seven steps, and retains the lowest training-loss mask. Only the packed mask and routing header are needed for inference.

The final fits use all 60,000 training images. The [checkpoint commit](https://github.com/GodlyDonuts/Neuron/commit/b9646f626671f594001cd89c8bcdd7b2f7955977) froze the models and evaluation code before Part 2 test scoring. The clocked fits used one NVIDIA Tesla V100 with PyTorch 2.10.0 and CUDA 12.6. The one-shot fit used NumPy on CPU. Numerical differences during optimization can affect quantization and bit selection. Use the supplied files for exact replay.

```sh
python3 -m pip install -r requirements-train.txt
python3 -m pytest -q
for fold in 0 1 2; do
  python3 -m neuron.single.train instant reset scan switch --fold "$fold"
done
python3 -m neuron.single.validate
python3 -m neuron.single.train instant reset scan switch --final
python3 -m neuron.single.evaluate --models runs/single/final
```

Training writes to `runs/single/`. Pass `--batch 1024` to limit memory for the scan and switch gradients on a smaller device. A CPU run can take considerably longer.
