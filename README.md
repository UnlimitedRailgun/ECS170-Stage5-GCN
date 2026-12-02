# ECS 170 Stage 5 — Citation graph classification

This project implements a two-layer graph convolutional network (GCN) in PyTorch to predict paper topics in Cora, Citeseer and Pubmed. It compares a 16-dimensional GCN, a 32-dimensional GCN and a feature-only MLP. The code fits the course's `local_code` and `script` template.

## Reproduce the experiments

Use Python 3.12 and the instructor's Stage 5 data archive. Extract the archive into this project so each of `stage_5_data/cora/`, `stage_5_data/citeseer/` and `stage_5_data/pubmed/` contains a `node` file and a `link` file. From the repository root, run the following commands in a virtual environment.

```shell
python -m pip install -r requirements.txt
python -m script.stage_5_script.run_experiments --data stage_5_data --output results
python -m script.stage_5_script.verify_results --results results --data stage_5_data
python -m script.stage_5_script.plot_results --results results --output figures
```

Training uses four CPU threads by default. To rerun, choose a new output directory and pass it to the verification and plotting commands. The reference environment used Python 3.12.13, PyTorch 2.14.1+cpu, NumPy 2.5.4 and SciPy 1.18.1.

## Experiment setup

Each dataset uses one stratified split with 20 training papers per class. The disjoint test set contains 150 papers per class for Cora and 200 per class for Citeseer and Pubmed. The split seed is 170. The full graph supplies node features and citation links. Only training labels enter the loss.

For each of the three graphs, the three models train for 150 full-batch epochs with model seeds 170, 171 and 172. The reference GCN uses 16 hidden units, ReLU, hidden dropout of 0.5 and symmetric normalization of the undirected citation graph with self-loops. Evaluation uses accuracy and macro-averaged precision, recall and F1 on the final checkpoint.

| Path | Contents |
| --- | --- |
| `local_code/base_class/` | Instructor-provided base classes |
| `local_code/stage_5_code/` | Citation data loader, model, experiment settings, evaluation and result writer |
| `script/stage_5_script/` | Training, verification and plotting commands |
| `results/run_summary.csv` | Generated metrics for the 27 experimental runs |
| `results/model_summary.csv` | Generated means and sample standard deviations across model seeds |

Each run writes epoch losses, test predictions and per-class scores. The seed-170 reference models also save their weights and node embeddings. The verification script recalculates the four metrics with scikit-learn and replays those checkpoints when the course data are available.

The GCN propagation rule follows Thomas N. Kipf and Max Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017. [Paper](https://openreview.net/forum?id=SJU4ayYgl)
