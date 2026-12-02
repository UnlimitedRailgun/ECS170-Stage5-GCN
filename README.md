# ECS 170 Stage 5 — Citation graph classification

This project implements a two-layer graph convolutional network (GCN) in PyTorch to predict paper topics in Cora, Citeseer and Pubmed. It compares a 16-dimensional GCN, a 32-dimensional GCN and a feature-only MLP. The code fits the course's `local_code` and `script` template.

## Reproduce the experiments

Use Python 3.12. Extract the instructor's archive so each of `stage_5_data/cora/`, `stage_5_data/citeseer/` and `stage_5_data/pubmed/` contains a `node` file and a `link` file. [Download the course data](https://drive.google.com/file/d/1L_MolRhZczh8eECQuTzABMXlVkyxl-yJ/view?usp=sharing)

From the repository root, run these commands in a virtual environment. The first training command reproduces the original 27 runs. The last command trains GCN-16 on ten separate splits of each dataset for the paper comparison.

```shell
python -m pip install -r requirements.txt
python -m script.stage_5_script.run_experiments --data stage_5_data --output results_new
python -m script.stage_5_script.verify_results --results results_new --data stage_5_data
python -m script.stage_5_script.plot_results --results results_new --output figures_new
python -m script.stage_5_script.run_split_study --data stage_5_data --output results_new/split_study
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

To check the published original runs without retraining, run `python -m script.stage_5_script.verify_results --results results --data stage_5_data`. This recomputes all four metrics, checks the saved splits and replays the three reference checkpoints. Omitting `--data` verifies the saved predictions and scores without the dataset download.

The GCN propagation rule follows Thomas N. Kipf and Max Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017. [Paper](https://openreview.net/forum?id=SJU4ayYgl)
