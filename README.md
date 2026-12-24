# EEE 443 · Neural Networks

**Şevval Erbay · Bilkent University · Fall 2026**

I implemented a perceptron and multilayer neural networks in Python using NumPy for the forward pass, backpropagation and weight updates. Across four assignments, I tested how activation functions, network width, learning rate, momentum and batch size affected convergence and prediction accuracy.

## Assignments

| Assignment | Experiments | Files |
| --- | --- | --- |
| [1 · Perceptron](Assignment%201/) | Learned a linear boundary for synthetic points, then classified banknotes using four features. Compared three learning rates over repeated runs. | [Brief](Assignment%201/EEE%20443-543-Fall%202026-27%20Assignment%201.pdf) · [Illustrated brief](Assignment%201/Assigment%201-Fall%202026-27.pdf) · [Python](Assignment%201/P1-22202658-ERBAY.py) · [Report](Assignment%201/P1-22202658-ERBAY.pdf) |
| [2 · Regression](Assignment%202/) | Approximated a 2D Gabor function and predicted the electrical output of a combined-cycle power plant. Compared the network with a linear least-squares baseline. | [Brief](Assignment%202/EEE%20443-543-Fall%202026-27%20Assignment%202.pdf) · [Illustrated brief](Assignment%202/Ass%C4%B1gnment%202.pdf) · [Python](Assignment%202/P2-22202658-ERBAY.py) · [Report](Assignment%202/P2-22202658-ERBAY.pdf) |
| [3 · MNIST](Assignment%203/) | Ran 11 digit classification experiments with 400 or 800 hidden units. Compared tanh in both layers against a ReLU hidden layer with sigmoid outputs. | [Brief](Assignment%203/Assignment3-Fall%202026-27.pdf) · [Illustrated brief](Assignment%203/Assignment%203-Fall%202026-27.pdf) · [Python](Assignment%203/P3-22202658-ERBAY.py) · [Report](Assignment%203/P3-22202658-ERBAY.pdf) |
| [4 · Fashion-MNIST](Assignment%204/) | Trained a 784 → 500 → 250 → 10 classifier with ReLU, sigmoid and softmax layers. Used cross-entropy, validation-based early stopping and checkpointing. | [Brief](Assignment%204/Assignment4-Fall%202026-27.pdf) · [Illustrated brief](Assignment%204/Assignment4-Fall%202026-27%20-%20with%20figures.pdf) · [Python](Assignment%204/P4-22202658-ERBAY.py) · [Report](Assignment%204/P4-22202658-ERBAY.pdf) |

## Results

| Task | Reported result | Evaluation |
| --- | --- | --- |
| Banknote authentication | **99.42% training accuracy** | 8 errors among 1,372 examples in the best run. All examples were used for training. |
| Gabor approximation | **1.129 × 10⁻⁴ mean test error** | The network with 30 hidden units and an initial learning rate of 0.3 reached the training target in all five trials. |
| Power plant regression | **4.243 MW mean test RMSE** | Averaged over three trials with hidden layers of 10 and 5 neurons. Linear regression averaged 4.547 MW on the same splits. |
| MNIST | **98.52% test accuracy** | Run 8 used 800 ReLU hidden units, sigmoid outputs, a learning rate of 0.05 and no momentum. |
| Fashion-MNIST | **88.37% test accuracy** | Run 1 reached its lowest validation loss at epoch 10. Training stopped at epoch 17 and restored the epoch 10 weights. |

The MNIST and Fashion-MNIST assignments used test accuracy to select configurations for follow-up runs. The reported test scores therefore reflect model selection on those test sets.

### How much training time did mini-batching save?

In [Fashion-MNIST runs 1, 5 and 6](Assignment%204/P4-22202658-ERBAY.pdf), I held the initial learning rate at 0.01 and momentum at zero. Each run used the same 50,000 training, 10,000 validation and 10,000 test images.

| Batch size | Epochs completed | Training time | Test accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 17 | 42 min 9 s | 88.37% |
| 20 | 50 | 6 min 48 s | 88.26% |
| 200 | 50 | 2 min 34 s | 84.30% |

A batch size of 20 cut total training time by **83.9%** while costing 0.11 percentage points of accuracy, or 11 additional errors on 10,000 images. These are single-run timings on the original machine.

## Running the code

From the repository root, install the dependencies with Python 3. The MNIST script uses `python-docx` to generate a Word report.

```bash
python -m pip install numpy matplotlib python-docx
```

### Data files

Keep each dataset beside its Python script. The scripts locate inputs relative to their own folders.

- **Assignment 1** reads the included [banknote CSV](Assignment%201/BankNote_Authentication.csv).
- **Assignment 2** generates the Gabor samples and reads the included [power plant workbook](Assignment%202/Folds5x2_pp.xlsx). The separate power plant ZIP contains only a line break and can be ignored.
- **Assignment 3** reads the included [MNIST archive](Assignment%203/mnist%20data%20set.zip) directly. Leave the nested ZIP files intact.
- **Assignment 4** requires the course archive `dataset-MNIST-fashion.zip`, which is missing from this repository. Place it in `Assignment 4/` with `mnist_fashion_train.csv` and `mnist_fashion_test.csv` at the root of the ZIP. Each row starts with a class label followed by 784 pixel values.

### Commands

The first command runs Assignment 1 in full. The others run shortened checks. Assignment 4 still requires its dataset in smoke mode.

```bash
python "Assignment 1/P1-22202658-ERBAY.py"
python "Assignment 2/P2-22202658-ERBAY.py" --fast
python "Assignment 3/P3-22202658-ERBAY.py" --smoke
python "Assignment 4/P4-22202658-ERBAY.py" --smoke
```

Remove `--fast` or `--smoke` for the full experiments. Assignment 2 also accepts `--part 1` or `--part 2`. Assignments 3 and 4 default to 50 epochs per run and accept `--epochs N`. The full MNIST comparison took about 25 hours and 40 minutes on the original machine.

### Outputs

Each script writes results inside its assignment folder.

| Assignment | Full-run folder | Contents |
| --- | --- | --- |
| 1 | `outputs/` | Decision boundaries, learning curves and success-rate plots |
| 2 | `output_erbay/` | Summary, error histories, Gabor maps and prediction plots |
| 3 | `outputs/` | Run summaries, epoch histories, plots and a Word report |
| 4 | `p4_outputs/` | Checkpoints, weights, split indices, learning curves and confusion matrices |

Assignments 3 and 4 keep their smoke tests in `smoke_outputs/` and `p4_smoke_outputs/`. Assignment 2 shares its output folder between modes, so save any full-run results you want to keep before using `--fast`.

## License

[CC0 1.0 Universal](LICENSE)
