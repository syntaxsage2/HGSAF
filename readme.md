## Datasets

We utilize two benchmark datasets in our study: **MDAD** and **DrugVirus**. The statistics of these datasets are summarized below:

| Dataset   | Drugs | Microbes | Observed Associations |
| :-------- | :---: | :------: | :-------------------: |
| **MDAD** | 1,373 | 173      | 2,470                 |
| **DrugVirus** | 175   | 95       | 933                   |

### Data Description
The data files usually include the following components:

* **`adj`**: The adjacency matrix representing known interactions between microbes and drugs.
* **`drugs`**: Mapping list containing drug names and their corresponding IDs.
* **`microbes`** / **`viruses`**: Mapping list containing microbe/virus names and their corresponding IDs.
* **`drugfeatures`**: Pre-processed feature matrix for drugs.
* **`microbefeatures`**: Pre-processed feature matrix for microbes.
* **`drugsimilarity`**: Integrated drug similarity matrix.
* **`microbesimilarity`**: Integrated microbe similarity matrix.

---

```markdown
## Installation

1. **Clone the repository**
   ```bash
   git clone [https://github.com/your_org/LAGTRD.git](https://github.com/your_org/LAGTRD.git)
   cd LAGTRD

```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Requirements

The project requires the following environment:

* python == 3.10.8
* pytorch == 2.1.2
* torch-geometric == 2.6.1
* scikit-learn == 1.5.2
* tqdm == 4.64.1
* numpy == 1.26.3
* scipy == 1.14.1

## Usage

To train the model and obtain predicted scores for microbe-drug associations, simply run the main script:

```bash
python main.py
```

## Outputs

Upon execution, the results will be saved in the `results/` directory:

* `results/figures/`: Contains visualization plots for training and validation metrics (e.g., loss curves).
* `results/logs/`: Contains detailed logs for each fold, recording metrics such as AUC, AUPR, etc.


