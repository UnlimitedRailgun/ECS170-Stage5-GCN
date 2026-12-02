# ECS 170 Stage 5 — Citation graph classification

This project implements a two-layer graph convolutional network (GCN) in PyTorch to predict paper topics in Cora, Citeseer and Pubmed. It compares a 16-dimensional GCN, a 32-dimensional GCN and a feature-only MLP. The code fits the course's `local_code` and `script` template.

## Reproduce the experiments

Use Python 3.12. Extract the instructor's archive so each of `stage_5_data/cora/`, `stage_5_data/citeseer/` and `stage_5_data/pubmed/` contains a `node` file and a `link` file. [Download the course data](https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view?usp=sharing)

From the repository root, run these commands in a virtual environment. They reproduce the original 27 runs, the ten-split comparison for all three datasets, and the Citeseer regularization and width comparisons.

```shell
python -m pip install -r requirements.txt
python -m script.stage_5_script.run_experiments --data stage_5_data --output results_new
python -m script.stage_5_script.verify_results --results results_new --data stage_5_data
python -m script.stage_5_script.plot_results --results results_new --output figures_new
python -m script.stage_5_script.run_split_study --data stage_5_data --output results_new/split_study
python -m script.stage_5_script.run_citeseer_control --data stage_5_data --baseline results_new/split_study/predictions.csv --output results_new/citeseer_control
python -m script.stage_5_script.run_citeseer_width_study --data stage_5_data --output results_new/citeseer_width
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
