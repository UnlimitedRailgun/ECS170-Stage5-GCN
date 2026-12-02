# ECS 170 Stage 5 — Citation graph classification

This project implements a two-layer graph convolutional network (GCN) in PyTorch to predict paper topics in Cora, Citeseer and Pubmed. It compares a 16-dimensional GCN, a 32-dimensional GCN and a feature-only MLP. The code fits the course's `local_code` and `script` template.

On the ten original Citeseer splits (170–179), a single two-layer GCN-64 averaged **67.425 ± 0.307%** (8,091/12,000 correct). With the same settings, its mean on ten new splits (230–239) was **66.52 ± 0.49%** (7,982/12,000). Of 20 fixed settings, one exceeded 67.4% on the original splits and none exceeded it on the new splits. [Ordinary GCN results](#citeseer-ordinary-gcn-on-two-groups-of-ten-splits)

On the ten original Citeseer splits, the fixed-schedule GCN-32 scored **66.49 ± 0.37%**, and an ensemble of two GCNs and a kernel classifier with label propagation scored **67.76 ± 0.34%**. On splits 220–229, the same models scored **65.16 ± 0.67%** and **66.37 ± 0.51%**, a paired gain of 1.21 points. Results use the course label budget and report means ± standard errors. [All methods and splits](results/citeseer_pretraining/summary.csv) · [Per-node predictions](results/citeseer_pretraining/predictions.csv)

## Reproduce the experiments

Use Python 3.12. Extract the instructor's archive so each of `stage_5_data/cora/`, `stage_5_data/citeseer/` and `stage_5_data/pubmed/` contains a `node` file and a `link` file. [Download the course data](https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view?usp=sharing)

Run these commands in a virtual environment from the repository root. They reproduce the original 27 experiments, the paper comparison and the Citeseer follow-ups.

```shell
python -m pip install -r requirements.txt
python -m script.stage_5_script.run_experiments --data stage_5_data --output results_new
python -m script.stage_5_script.verify_results --results results_new --data stage_5_data
python -m script.stage_5_script.run_split_study --data stage_5_data --output results_new/split_study
python -m script.stage_5_script.run_citeseer_control --data stage_5_data --baseline results_new/split_study/predictions.csv --output results_new/citeseer_control
python -m script.stage_5_script.run_citeseer_width_study --data stage_5_data --output results_new/citeseer_width
python -m script.stage_5_script.run_citeseer_features --data stage_5_data --output results_new/citeseer_features
python -m script.stage_5_script.run_citeseer_word_expansion --data stage_5_data --output results_new/citeseer_word_expansion
python -m script.stage_5_script.run_citeseer_pretraining --data stage_5_data --output results_new/citeseer_pretraining
python -m script.stage_5_script.run_citeseer_checkpoints --data stage_5_data --output results_new/citeseer_checkpoints
python -m script.stage_5_script.run_citeseer_plain_gcn --data stage_5_data --reference results/citeseer_plain_gcn/per_split.csv --output results_new/citeseer_plain_gcn
python -m script.stage_5_script.plot_results --results results_new --output figures_new
```

The trainer requires a new or empty output folder. For another run, choose a fresh name and use it throughout the commands. The recorded environment used Python 3.12.13, PyTorch 2.14.1+cpu, NumPy 2.5.4, SciPy 1.18.1 and four CPU threads.

## Experiment setup

Each split uses 20 training papers per class. The disjoint test set contains 150 papers per class for Cora and 200 per class for Citeseer and Pubmed. The full graph supplies node features and citation links. Only training labels enter the loss.

For the original experiments, the split seed is 170. Each of the three models trains for 150 full-batch epochs on each graph with model seeds 170, 171 and 172. The reference GCN uses 16 hidden units, ReLU, hidden dropout of 0.5 and symmetric normalization of the undirected citation graph with self-loops. Evaluation uses accuracy and macro-averaged precision, recall and F1 at the final epoch. The ablations and fixed-split results give each model seed equal weight. The fixed-split uncertainty is the sample standard deviation across the three seeds.

The supplementary study fixes the GCN-16 model seed at 170 and varies only the split seed from 170 through 179. Its accuracy is the mean over the ten splits. The standard error is the sample standard deviation of the ten accuracy percentages divided by the square root of ten. Kipf and Welling report the same uncertainty statistic in Table 2, using different test-set sizes and validation-based early stopping. [Paper, page 7](https://arxiv.org/pdf/1609.02907#page=7)

## Results used in the report

The original Cora GCN-16 run with split seed 170 and model seed 170 classified 837 of 1,050 test papers correctly. Each prediction is identified by its course node ID. [Cora predictions](results/cora/gcn16/170/predictions.csv)

| Path | Contents |
| --- | --- |
| `local_code/base_class/` | Instructor-provided base classes |
| `local_code/stage_5_code/` | Citation data loader, model, experiment settings, evaluation and result writer |
| `script/stage_5_script/` | Training, verification and plotting commands |
| [Run summary](results/run_summary.csv) | Four classification metrics and exact correct counts for all 27 original runs |
| [Model summary](results/model_summary.csv) | Fixed-split means and sample standard deviations across the three model seeds |
| [Cora](results/cora/gcn16/170/), [Citeseer](results/citeseer/gcn16/170/), [Pubmed](results/pubmed/gcn16/170/) | Original reference predictions, epoch losses, confusion matrices, weights and embeddings |
| [Training curves](figures/convergence.png) | Figure 2, computed from all 27 recorded 150-epoch loss histories |
| [Ten-split summary](results/split_study/summary.csv) | Mean accuracy, sample SD and standard error for each dataset |
| [Per-split scores](results/split_study/per_split.csv) and [predictions](results/split_study/predictions.csv) | Counts for all 30 supplementary runs and their individual test predictions |
| [Citeseer control summary](results/citeseer_control/summary.csv), [paired scores](results/citeseer_control/per_split.csv) and [predictions](results/citeseer_control/predictions.csv) | Same ten test sets and 150 epochs, with input and hidden dropout and zero biases |
| [Citeseer width summary](results/citeseer_width/summary.csv), [per-split scores](results/citeseer_width/per_split.csv), [predictions](results/citeseer_width/predictions.csv) and [settings](results/citeseer_width/settings.json) | Paired GCN-16 and GCN-32 results on 30 splits, with two input-dropout variants on the middle ten |

To check the published original runs without retraining, run `python -m script.stage_5_script.verify_results --results results --data stage_5_data`. This recomputes all four metrics, checks the saved splits and replays the three reference checkpoints. Omitting `--data` verifies the saved predictions and scores without the dataset download.

The GCN propagation rule follows Thomas N. Kipf and Max Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017. [Paper](https://openreview.net/forum?id=SJU4ayYgl)

## Comparison with Table 2

The paper and course columns give mean test accuracy ± standard error across ten splits. The course test sets are balanced by class and contain 1,200 Citeseer, 1,050 Cora and 600 Pubmed nodes. The paper uses 1,000 test nodes. [Table 2, random splits](https://arxiv.org/pdf/1609.02907#page=7)

| Dataset | Paper (%) | Course GCN-16 (%) | Difference (percentage points) |
| --- | ---: | ---: | ---: |
| Citeseer | 67.9 ± 0.5 | 65.78 ± 0.26 | −2.12 |
| Cora | 80.1 ± 0.5 | 80.63 ± 0.40 | +0.53 |
| Pubmed | 78.9 ± 0.7 | 79.28 ± 0.60 | +0.38 |

On Citeseer the AI topic accounts for 249 of 3,312 nodes. Each course test set gives it one-sixth of the weight. The baseline correctly classified 678 of the 2,000 AI test appearances across the ten splits (33.9%).

The paired Citeseer control adds dropout of 0.5 to input features and fixes both biases at zero, following the authors' layer settings. It retains the baseline's hidden dropout, model seed, training labels and fixed 150-epoch budget. Its mean was **66.39 ± 0.41%**, a paired gain of **0.61 percentage points** and **1.51 points below** the paper. [Authors' GCN implementation](https://github.com/tkipf/gcn/tree/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn)

### Citeseer hidden width

Each width uses the same 120 training and 1,200 test nodes within a split, model seed 170 and 150 epochs. Both biases are trainable. The first ten splits are the ones used for the three-dataset comparison above. We chose the next two blocks before running this follow-up. On seeds 180–189 we compared four settings. On seeds 190–199 we compared only the two prespecified widths. All three blocks draw from the same course graph.

| Split seeds | GCN-16 accuracy (%) | GCN-32 accuracy (%) | Paired change (pp) |
| --- | ---: | ---: | ---: |
| Original (170–179) | 65.78 ± 0.26 | 66.49 ± 0.37 | +0.71 ± 0.33 |
| Candidate comparison (180–189) | 65.69 ± 0.68 | 66.08 ± 0.75 | +0.38 ± 0.20 |
| Width confirmation (190–199) | 65.23 ± 0.49 | 65.33 ± 0.50 | +0.10 ± 0.20 |

Entries are means ± standard errors across the ten splits in the row. For the last column, both the mean and its standard error use the ten unrounded within-split differences. On the original splits, GCN-32 was 1.41 percentage points below the paper's Citeseer mean of 67.9%. On seeds 180–189, adding 50% input dropout gave 65.48% with 16 units and 66.02% with 32 units. Both of those variants keep trainable biases and hidden dropout at 0.5. In the prediction file, each row identifies one test paper on one split, and each model column gives its predicted class index. Empty cells mean that the model was not run on that split.

### Citeseer ordinary GCN on two groups of ten splits

The comparison used one two-layer GCN with the original word features and citation edges. Each split used 20 training and 200 test nodes per class. Model seed 170 was fixed throughout. Ten training settings were specified in advance, each evaluated at 75 and 150 epochs. The 230–239 split seeds were also fixed before test scoring. Both groups resample the same course graph.

| Setting | Original 170–179, mean ± SE (%) | New 230–239, mean ± SE (%) |
| --- | ---: | ---: |
| Reference GCN-32, 150 epochs | 66.49 ± 0.37 | 65.89 ± 0.52 |
| GCN-64, 75 epochs | 67.425 ± 0.307 | 66.52 ± 0.49 |

The GCN-64 used 50% dropout on inputs and hidden activations, both biases fixed at zero, Adam with learning rate 0.01, and first-layer weight decay 0.002. It had the highest observed mean in the grid on each group. Its original-split accuracy exceeded 67.4% by 0.025 percentage points. Its new-split accuracy fell 0.88 points below 67.4%. Selecting the best of 20 results makes the original maximum exploratory. The paper's Citeseer reference is 67.9 ± 0.5%. [Paper, Table 2](https://arxiv.org/pdf/1609.02907#page=7)

The reproduction command above runs the reported GCN-64 on both groups. To run all 20 settings, use a separate output directory. Each run writes node-level predictions, per-split counts, group means and epoch losses. The reference check verifies the correct count and a SHA-256 digest of every ordered set of 1,200 node IDs, true classes and predictions. [All settings and scores](results/citeseer_plain_gcn/summary.csv) · [Per-split counts and prediction digests](results/citeseer_plain_gcn/per_split.csv) · [Training curves](results/citeseer_plain_gcn/training_curve.csv) · [Settings](results/citeseer_plain_gcn/settings.json)

```shell
python -m script.stage_5_script.run_citeseer_plain_gcn --all-settings --data stage_5_data --reference results/citeseer_plain_gcn/per_split.csv --output results_new/citeseer_plain_gcn_grid
```

### Citeseer pretraining and single-GCN controls

All models use the same 120 labels (20 per class) and 1,200 test papers (200 per class) within a split. The baseline is the original two-layer GCN with 32 hidden units and a fixed 150-epoch schedule. The six pretraining-study methods were compared on seeds 170–179. The highest original-split mean determined which method to highlight before inspecting the new 220–229 results. The new splits resample the same graph and can share nodes with earlier splits. The single-GCN schedule control subsequently used the same two blocks. Every table entry gives equal weight to the ten splits in its column.

| Method | Original 170–179 (%) | Fresh 220–229 (%) | Paired gain, fresh (pp) |
| --- | ---: | ---: | ---: |
| GCN-32, fixed schedule | 66.49 ± 0.37 | 65.16 ± 0.67 | 0.00 |
| GCN-32, fold-selected schedule | 66.64 ± 0.23 | 65.53 ± 0.80 | 0.38 |
| GCN-32 with pretrained features | 66.13 ± 0.39 | 64.96 ± 0.55 | -0.20 |
| Linear classifier on pretrained features | 63.28 ± 0.54 | 62.84 ± 0.78 | -2.32 |
| Validated kernel ridge classifier | 66.73 ± 0.48 | 66.23 ± 0.35 | 1.08 |
| Three-model ensemble | 67.48 ± 0.31 | 66.36 ± 0.50 | 1.20 |
| Ensemble with label propagation | 67.76 ± 0.34 | 66.37 ± 0.51 | 1.21 |

The graph encoder learns from the course features and citation graph by distinguishing original from shuffled features. It has 512 hidden units and a PReLU activation. Unlabeled loss reached its minimum at epoch 523, and training ended at 553. The pretrained-input GCN appends encoder features to the original words. A kernel ridge classifier combines graph-smoothed words and encoder features. Leave-one-out validation on the 120 fitting labels selects its mixture, kernel and ridge penalty. The fixed ensemble equally averages the centered, unit-normalized class scores of the original GCN-32, the pretrained-input GCN-32 and that kernel classifier. Its propagated variant runs 12 updates over citation and text neighbors, clamping only the 120 training labels. Its gain over the paired ordinary GCN was 1.27 ± 0.34 percentage points on the original splits and 1.21 ± 0.32 points on the fresh ones. [Deep Graph Infomax](https://arxiv.org/abs/1809.10341) · [Settings](results/citeseer_pretraining/settings.json)

The separate single-GCN control uses the original word vectors and citation edges. Four stratified folds within each training set compare two dropout/bias settings and six durations (25, 50, 75, 100, 150 and 200 epochs). Each fold fits on 15 papers per class and validates on five. We rank settings by total validation correct, then lowest summed cross-entropy. Each split’s winner is refitted on all 120 training labels before test evaluation. [Settings](results/citeseer_checkpoints/evaluation/settings.json)

| Experiment | Validation | Test evaluation | Training curves |
| --- | --- | --- | --- |
| Unsupervised pretraining and readouts | [Leave-one-out scores](results/citeseer_pretraining/validation.csv) | [Summary](results/citeseer_pretraining/summary.csv), [four metrics per split](results/citeseer_pretraining/per_split.csv), [predictions](results/citeseer_pretraining/predictions.csv) | [Plot](figures/citeseer_pretraining.png), [pretraining loss](results/citeseer_pretraining/pretraining_curve.csv), [GCN loss](results/citeseer_pretraining/training_curve.csv) |
| Single-GCN training schedule | [Original](results/citeseer_checkpoints/validation_original.csv), [fresh](results/citeseer_checkpoints/validation_fresh.csv) | [Summary](results/citeseer_checkpoints/evaluation/summary.csv), [four metrics per split](results/citeseer_checkpoints/evaluation/per_split.csv), [predictions](results/citeseer_checkpoints/evaluation/predictions.csv) | [Epoch losses](results/citeseer_checkpoints/evaluation/training_curve.csv) |

### Citeseer full-vocabulary word expansion

The baseline and expanded-input models use the same two-layer GCN-32, citation adjacency, model seed 170 and 150 epochs. A document keeps 35% of its original row-normalized word vector and receives 65% from its ten closest documents. We find these neighbors by cosine similarity of TF-IDF vectors enriched with their citation-neighborhood mean. Positive cosine similarities are cubed and normalized within each row. This expands the input in the original 3,703-dimensional vocabulary. Both GCN layers still propagate along the original citation graph.

| Split seeds | Original GCN-32 (%) | Expanded GCN-32 (%) | Expansion gain (pp) | Expanded + propagation (%) | Fold-selected condition (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original (170–179) | 66.49 ± 0.37 | 66.24 ± 0.29 | -0.25 ± 0.15 | 66.40 ± 0.25 | 66.46 ± 0.33 |
| Fresh (210–219) | 65.03 ± 0.61 | 65.21 ± 0.61 | +0.17 ± 0.24 | 65.38 ± 0.57 | 65.58 ± 0.66 |

Each accuracy is the mean and standard error over ten random splits. The gain is paired within each split. The optional propagation step takes the GCN probabilities and fixes the fitting nodes to their known labels. It runs twelve updates, each retaining 25% of the original probability and averaging the rest equally over citation and text neighbors. The plain expanded GCN uses its highest-logit class directly.

The fold-selected column chooses among the original and expanded GCNs with and without propagation. Within each split, four stratified folds fit on 15 labeled nodes per class and validate on the other five. Ties favor the original GCN, then the expanded GCN, then the two propagated versions. The choice is fixed before scoring the 1,200 test nodes. A final fit uses all 20 training labels per class. Seed ranges 210–219 and 170–179 yield different draws from the same 3,312-node graph, so papers can recur across splits.

An earlier comparison chose among the original inputs, TF-IDF, 64-component latent semantic features and two neighborhood-averaged latent variants. The training-fold selection achieved 66.18% on seeds 170–179 and 65.00% on 200–209. Those results are recorded alongside the full-vocabulary follow-up.

| Experiment | Training-fold scores | Test results and predictions | Learning curves |
| --- | --- | --- | --- |
| Initial input comparison | [Original](results/citeseer_features/validation_original.csv), [fresh](results/citeseer_features/validation_fresh.csv) | [Summary](results/citeseer_features/evaluation/summary.csv), [four metrics per split](results/citeseer_features/evaluation/per_split.csv), [node predictions](results/citeseer_features/evaluation/predictions.csv), [settings](results/citeseer_features/evaluation/settings.json) | [Loss per epoch](results/citeseer_features/evaluation/training_curve.csv) |
| Full-vocabulary expansion | [Original](results/citeseer_word_expansion/validation_original.csv), [fresh](results/citeseer_word_expansion/validation_fresh.csv) | [Summary](results/citeseer_word_expansion/evaluation/summary.csv), [four metrics per split](results/citeseer_word_expansion/evaluation/per_split.csv), [node predictions](results/citeseer_word_expansion/evaluation/predictions.csv), [settings](results/citeseer_word_expansion/evaluation/settings.json) | [Plot](figures/citeseer_word_expansion.png), [loss per epoch](results/citeseer_word_expansion/evaluation/training_curve.csv) |
