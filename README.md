# GLINT:Guiding Language Models with Temporal Instruction for Forecasting


## Introduction

GLINT figures out whether forecasting behavior can be taught to
a general-purpose language model under the constraint that time
series data cannot be scaled arbitrarily through pretraining. In this work, we propose GLINT, a temporal distillation framework that transfers
forecasting behavior from a lightweight temporal forecasting model to an
LLM during training, while retaining the LLM as the sole inferencetime model. Extensive experiments across benchmark datasets and
real-world epidemic forecasting tasks demonstrate that
lightweight structured temporal instruction enables effective full-shot, few-shot, and zero-shot forecasting without reliance on large-scale
time-series pretraining or inference-time temporal modules. Our
results suggest that teaching forecasting behavior through structured temporal guidance provides a complementary and scalable
alternative to purely scale-driven approaches for adapting LLMs to
time-dependent domains.


<p align="center" id="fig-pipeline">
    <img src="assets/pipeline.png" width="500"> 
    <br>
    <strong>Figure 1:</strong> Overview of temporal distillation framework of GLINT.
</p>

## Prerequisites
Before proceeding, ensure Python 3.12 is installed. Install the required dependencies with the following command:

```
pip install -r requirements.txt
```

## Dataset Preparation

### Long-term Forecasting
Acquire datasets from [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy). Organize them in the `./datasets` directory as shown below:

```
datasets
├── electricity
│   └── electricity.csv
├── ETT-small
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── traffic
│   └── traffic.csv
└── weather
    └── weather.csv
```

## Preparing Word Token Embeddings

Execute the command below to extract principal components from the word token embeddings:

```
python pca.py
```

These embeddings will be saved in `./wte_pca_500.pt`.

## Model Training

Training scripts are located in the `./scripts` folder. For instance, to train the GLINT model on the ETTh1 dataset for long-term forecasting, execute:

```
bash scripts/long_term_forecasting/ETTh1.sh
```

To train the GLINT model on the ETTh1 dataset and evaluate on ETTm1 and ETTm2 datasets for zero-shot forecasting, you can execute the following command:

```
bash scripts/zero_shot_forecasting/ETTh1.sh 
```

- Trained models will be saved in `./checkpoints`.

- Detailed summaries of performance metrics can be found in `{$exp_name}_result_{$task_name}.txt`.


## Acknowledgements

We are deeply grateful to the authors of the following repositories for their foundational model implementations:

- [Autoformer](https://github.com/thuml/Autoformer)
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [PatchTST](https://github.com/yuqinie98/PatchTST)
- [Crossformer](https://github.com/Thinklab-SJTU/Crossformer)
