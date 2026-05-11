# Neural Graph Simulator for Complex Systems

This is the official implementation of *Neural Graph Simulator for Complex Systems*.

![Schematic diagram of the Neural Graph Simulator (NGS)](./NGS_concept.png)


## Requirements
This project uses uv for for Python environment and dependency management.

Required tools:
    - Python: >=3.13, \<3.14
    - uv: lateset stable version

To setup the environment, run the following command:
```bash
# Install dependencies and create a local virtual environment
uv sync
```
This will create a local .venv directory and install exactly the same package versions as defined in `uv.lock`.

To activate the environment, run the following command:
```bash
source .venv/bin/activate
```

## Mathematical Systems on Static Graph

### Dataset Generation
For both heat diffusion and coupled Rössler systems, dataset generation codes are provided at the corresponding directories under the name of `generate_dataset.py`. The codes simulates dynamical complex systems using numerical solvers and stores the results in the `data` directory.

#### Heat diffusion system
```bash
python heat/generate_dataset.py heat_train --num_nodes 100 200 --mean_degree 2.0 4.0 --max_time 1.0 -1.0 --num_steps 20 -1 --dt_delta 0.8 --num_samples=1000 --hot_ratio 0.2 0.8 --dissipation 0.1 2.0 --seed=0
```
The options are as follows:
- `--num_nodes`: number of nodes in the graph are randomly selected from the range specified by the argument
- `--mean_degree`: mean degree of the graph are randomly selected from the range specified by the argument
- `--max_time`: $T_{int}$ and $T_{ext}$. If $T_{ext}$ is given as negative number, end the simulation at $T_{int}$
- `--num_steps`: number of steps of the simulation for $T_{int}$ and $T_{ext}$. Similar to `--max_time`, if the number of steps is negative, end the simulation at $T_{int}$
- `--dt_delta`: value between 0 and 1 that indicates by what percentage $\Delta t$ can vary from the mean.
- `--num_samples`: number of samples to generate.
- `--hot_ratio`: ratio of the hot nodes in the initial condition. The hot nodes are randomly selected from the graph.
- `--dissipation`: dissipation rates are randomly selected from the range specified by the argument.
- `--seed`: seed for the random number generator.

This will create a `data/heat_train.pkl` file, containing the simulation results of the heat system.

```bash
python heat/generate_dataset.py heat_test_int --num_nodes 100 200 --mean_degree 2.0 4.0 --max_time 1.0 2.0 --num_steps 20 20 --dt_delta 0.8 --num_samples=50 --hot_ratio 0.2 0.8 --dissipation 0.1 2.0 --seed=1

python heat/generate_dataset.py heat_test_ext --num_nodes 2000 3000 --mean_degree 2.0 4.0 --max_time 1.0 2.0 --num_steps 20 20 --dt_delta 0.8 --num_samples=50 --hot_ratio 0.2 0.8 --dissipation 0.1 2.0 --seed=2
```
To create a test dataset with different graph scales and time extrapolation, use the above commands.

#### Coupled Rössler system
Similar to the heat system, we can create a train dataset and test datasets for the coupled Rössler system as follows:

```bash
python rossler/generate_dataset.py rossler_train --num_nodes 100 200 --mean_degree 2.0 4.0 --max_time 40.0 -1.0 --num_steps 40 -1 --dt_delta 0.5 --num_samples=1000 --a 0.1 0.3 --b 0.1 0.3 --c 5.0 7.0 --coupling 0.01 0.05 --seed=3

python rossler/generate_dataset.py rossler_test_int --num_nodes 100 200 --mean_degree 2.0 4.0 --max_time 40.0 50.0 --num_steps 40 10 --dt_delta 0.5 --num_samples=50 --a 0.1 0.3 --b 0.1 0.3 --c 5.0 7.0 --coupling 0.01 0.05 --seed=4

python rossler/generate_dataset.py rossler_test_ext --num_nodes 2000 3000 --mean_degree 2.0 4.0 --max_time 40.0 50.0 --num_steps 40 10 --dt_delta 0.5 --num_samples=50 --a 0.1 0.3 --b 0.1 0.3 --c 5.0 7.0 --coupling 0.01 0.05 --seed=5
```
The options are as follows:
- `--a`, `--b`, `--c`: parameters of the Rössler system are randomly selected from the range specified by the argument.
- `--coupling`: coupling strength between the nodes are randomly selected from the range specified by the argument.

The options that are not mentioned are the same as the heat system.


### Training
To train the models in the paper, `train.py` in each system's directory is available. To train the NGS with default hyperparmeters, run the following commands:

```bash
python heat/train.py
python rossler/train.py
```

Hyperparmeters can be modified using arguments. For example, to train the NGS on the heat system with different hidden dimension and learning rate, run the following command:
```bash
python heat/train.py --emb_dim=16 --lr_max 1e-4
```

After running the `train.py`, the result directory will be created at `result/exp_id`, where *exp_id* is given as random 8-character string.
In the result directory, the following files are created:

- `hyperparameter.yaml`: hyperparameters used for the training
- `checkpoint.pth`: the trained model weights with minimum validation loss
- `loss.txt`: Human-readable CSV file with training and validation errors

### Evaluation
The code for evaluation of the trained model are provided in the `evaluate.py` file in each system's directory. To evaluate the NGS with trained under experiment id of *exp_id*, run the following command:

```bash
python heat/evaluate.py --exp_id=<exp_id>
python rossler/evaluate.py --exp_id=<exp_id>
```

The evaluation code will run all the experiments reported in the paper and report the accuracy and efficiency metrics. Furthermore, predicted trajectories will be stored in the corresponding result directory. For coupled Rössler system, Lyapunov exponents will also be computed and stored in the result directory.

## Mathematical Systems on Temporal Graph

### Dataset Generation
Similar to the static graph systems, dataset generation codes are provided at the corresponding directories under the name of `kuramoto/generate_dataset.py`. The codes simulates dynamical complex systems using numerical solvers and stores the results in the `data` directory.

```bash
python kuramoto/generate_dataset.py kuramoto_train --num_nodes 100 200 --max_time 5.0 --num_steps 20 --dt_delta 0.6 --num_samples=1000 --coupling 0.1 0.9 --seed=6
```

Note that only a single time domain is utilized for the Kuramoto system, and therefore, `--max_time` and `--num_steps` are single-valued arguments.

$\theta_\text{th}=\pi/2$ is the default value where the graph is static, fully connected and DOP853 solver is used. This will be used as the train dataset of the NGS with various $\theta_\text{th}$. $\theta_\text{th}$ can be changed by the `--threshold` argument. For example, when `--threshold=6`, $\theta_\text{th}=\pi/6$ and the graph is temporal with LSODA solver.


### Training and Evaluation
Similar to the static graph systems, training and evaluation codes are provided at the corresponding directories under the name of `kuramoto/train.py` and `kuramoto/evaluate.py`.
To train and evaluate the NGS with default hyperparmeters, run the following commands:
```bash
python kuramoto/train.py
python kuramoto/evaluate.py --exp_id=<exp_id>
```


## Spatiotemporal Real-world Datasets

### PEMS-BAY dataset
We use the publicly available PEMS-Bay dataset, which is available at https://www.kaggle.com/datasets/scchuy/pemsbay/data.
The dataset should be stored in the `data/PEMS-BAY` directory.

### PV-US dataset
We use the publicly available PV-US dataset, which can be accessed at https://www.nrel.gov/grid/solar-power-data. The data from the East and West regions should be concatenated concatenated and stored in `east.h5` and `west.h5` files at `data/PV-US` directory.

### Training and Evaluation
Similar to the Mathematical systems, training and evaluation codes are provided at the corresponding directories.
To train and evaluate for the PEMS-BAY dataset,
```bash
python traffic/train.py
python traffic/evaluate.py --exp_id=<exp_id>
```

For the PV-US dataset,
```bash
python pvus/train.py
python pvus/evaluate.py --exp_id=<exp_id>
```


## Baseline models
The training codes for the baseline models are provided in `baseline` directory. The single file includes both training and evaluation codes.
