# GRADE

Gaussianization residual-based AI-generated image detection

---

<font size=4><b> Table of Contents </b></font>

- [Quick Start](#-quick-start)
  - [Environments](#1-environments)
  - [Download Data](#2-download-data)
  - [Preprocessing](#3-preprocessing-optional)
  - [Training](#4-training-optional)
  - [Evaluation](#5-evaluation)

---

## ⏳ Quick Start

### 1. Environments

<a href="#top">[Back to top]</a>

```
python=3.12.12
torch=2.4.1
torchvision=0.19.1
```

### 2. Download Data

<a href="#top">[Back to top]</a>

The provided datasets are:

| Dataset Name | Notes |
| ------------- | ------ |
| GenImage | [Link](https://github.com/GenImage-Dataset/GenImage)|

### 3. Preprocessing

<a href="#top">[Back to top]</a>

To start preprocessing your dataset, please follow these steps:

1. Open the [`./preprocessing/config.yaml`](./preprocessing/config.yaml) and locate the line `default: DATASET_YOU_SPECIFY`. Replace `DATASET_YOU_SPECIFY` with the name of the dataset you want to preprocess, such as `genimage`.

2. Specify the `dataset_root_path` in the config.yaml file. Search for the line that mentions dataset_root_path. By default, it looks like this: ``dataset_root_path: ./datasets``.
Replace `./datasets` with the actual path to the folder where your dataset is arranged. 

Once you have completed these steps, you can proceed with running the following line to do the preprocessing:

```
cd preprocessing

python preprocess.py
```

### 4. Training

<a href="#top">[Back to top]</a>

```
python training/train.py \
--detector_path ./training/config/detector/grade.yaml
```

You can also adjust the training and testing datasets using the command line, for example:

```
python training/train.py \
--detector_path ./training/config/detector/grade.yaml  \
--train_dataset "gen_stable_diffusion_v_1_4" \
--test_dataset "gen_ADM" "gen_BigGAN" "gen_glide" "gen_Midjourney" "gen_stable_diffusion_v_1_4" "gen_VQDM"
```

By default, the checkpoints and features will be saved during the training process. If you do not want to save them, run with the following:

```
python training/train.py \
--detector_path ./training/config/detector/grade.yaml  \
--train_dataset "gen_stable_diffusion_v_1_4" \
--test_dataset "gen_ADM" "gen_BigGAN" "gen_glide" "gen_Midjourney" "gen_stable_diffusion_v_1_4" "gen_VQDM" \
--no-save_ckpt \
--no-save_feat
```

For **multi-gpus training** (DDP), please refer to:

```
python3 -m torch.distributed.launch --nproc_per_node=[Number of available GPUs] \ 
training/train.py \
--detector_path ./training/config/detector/grade.yaml \
--train_dataset "gen_stable_diffusion_v_1_4" \
--test_dataset "gen_ADM" "gen_BigGAN" "gen_glide" "gen_Midjourney" "gen_stable_diffusion_v_1_4" "gen_VQDM"
```

To train other detectors using the code mentioned above, you can specify the config file accordingly.

### 5. Evaluation

If you only want to evaluate the detectors to produce the results of the cross-dataset evaluation, you can use the the [`test.py`](./training/test.py) code for evaluation. Here is an example:

```
python training/test.py \
--detector_path ./training/config/detector/grade.yaml  \
--test_dataset "gen_ADM" "gen_BigGAN" "gen_glide" "gen_Midjourney" "gen_stable_diffusion_v_1_4" "gen_VQDM"  \
--weights_path path/to/best.pth
```



## Acknowledgement
This project was developed with reference to [
DeepfakeBench](https://github.com/SCLBD/DeepfakeBench).


## Citation
```
```