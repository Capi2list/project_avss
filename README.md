# Audio-visual source separation project

<p align="center">
  <a href="#about">About</a> •
  <a href="#metrics">Metrics</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#demo-notebook">Demo notebook</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This repository based on [pytorch_project_template](https://github.com/Blinorot/pytorch_project_template). It contains the implementation of audio-visual source separation models - AV-Sepformer, RTFS-Net and ConvTasNet based on these papers [AV-SepFormer: Cross-Attention SepFormer for Audio-Visual Target Speaker Extraction](https://arxiv.org/pdf/2306.14170), [RTFS-Net: Recurrent Time-Frequency Modelling for Efficient Audio-Visual Speech Separation](https://arxiv.org/pdf/2309.17189) and [Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation](https://arxiv.org/pdf/1809.07454). Repo contains the demo notebook, so you can easily deploy and test model perfomance on your own dataset. 

## Metrics

There is a table that presents models performance on a private DLA dataset. You can measure these metrics on your own dataset using `inference.py`.

| Model                     | SI-SNRi (dB) ↑ | PESQ ↑    | STOI ↑    | SDRi (dB) ↑ |
| ------------------------- | -------------- | --------- | --------- | ----------- |
| ConvTasNet                | 5.49           | 1.397     | 0.775     | 5.35        |
| RTFS-Net-4 (Downsample-2) | 8.71           | 1.834     | 0.861     | 9.25        |
| RTFS-Net-4 (Downsample-3) | 7.67           | 1.675     | 0.837     | 8.24        |
| RTFS-Net-4 (Downsample-4) | 8.44           | 1.757     | 0.849     | 9.04        |
| RTFS-Net-6 (Downsample-2) | 5.62           | 1.489     | 0.795     | 6.29        |
| RTFS-Net-3 (Downsample-2) | 3.43           | 1.327     | 0.741     | 4.00        |
| AV-SepFormer              | **10.98**      | **1.972** | **0.890** | **11.36**   |
## Installation

Project works on python version 3.11.18.

Follow these steps to install the project:

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n project_env python=3.11.18

   # activate env
   conda activate project_env
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/PYTHON_VERSION/bin/python3 -m venv project_env

   # alternatively, using default python version
   python3 -m venv project_env

   # activate env
   source project_env/bin/activate
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```

2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```

## How To Use

To train a model, run the following command:

```bash
python3 train.py -cn=CONFIG_NAME HYDRA_CONFIG_ARGUMENTS
```

Where `CONFIG_NAME` is a config from `src/configs` and `HYDRA_CONFIG_ARGUMENTS` are optional arguments.

To run inference (evaluate the model or save predictions):

```bash
python3 inference.py HYDRA_CONFIG_ARGUMENTS
```
You can download models checkpoints:

```bash
python3 src/scripts/download_data.py --output_dir=OUTPUT_DIR
```
To calculate SI-SNRi, SDRi, PESQ and STIO metrics on your outputs use `calc_metrics.py`:

```bash
python3 calc_metrics.py --truth_dir=TRUTH_DIR --s1_dir=S1_DIR --s2_dir=S2_DIR
```

## Examples

If you want to replicate the best model checkpoint use `train.yaml` (for example train sepformer):

```bash
python3 train.py -cn=baseline model=av_sepformer
```

If you want to run inference with :

```bash
python3 inference.py -cn=inference
    model=rtfs_net_4_downsample_2 \
    datasets=custom_eval \
    datasets.val.data_dir="PATH_TO_YOUR_DATASET" \
    inferencer.from_pretrained="PATH_TO_MODEL_CHECKPOINT"
```


## Demo notebook

Open [avss_demo.ipynb](avss_demo.ipynb) in Kaggle or Google Colab, select runtime (GPU or CPU),
add testing dataset. In the case of kaggle enable internet for github repository cloning.

In notebook you should change the following set of variables: DATA_DIR, TURTH_DIR, MODELS and output_dir if you want.

'Data_DIR' must contain audio data, with 16kHz sample rate, corresponding the folders 'audio/mix', 'audio/s1', 'audio/s2' and video data
such as .npz files containing speaker lips for every video frame as images.

Run each cells sequentially. Demo notebook prepares environment, downloads checkpoint weights,
generate two .wav speech tracks per mixture and computes metrics: SI-SNRi, SDRi, PESQ-WB and STOI.

Predictions, logs, and results are saved in 'OUTPUT_DIR'.

## Generative AI Disclosure

GPT-6.1 Sol High assisted with preparing demo notebook and prompt logs from chat.
Prompt logs from chat in web version: [genai_prompt_logs](genai_prompt_logs.md)



## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
