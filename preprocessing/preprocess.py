# author: Younghun Kim
# email: younghun1664@kaist.ac.kr
# date: 2025-08-08
# description: Data pre-processing script for AIGC dataset.

"""
Original dataset structure before the preprocessing:

- genimage
    - ADM
        - imagenet_ai_0508_adm
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - glide
        - imagenet_glide
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - Midjourney
        - imagenet_midjourney
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - BigGAN
        - imagenet_ai_0419_biggan
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - VQDM
        - imagenet_ai_0419_vqdm
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - stable_diffusion_v_1_4
        - imagenet_ai_0419_sdv4
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - stable_diffusion_v_1_5
        - imagenet_ai_0419_sdv5
            - train
                - ai
                - nature
            - val
                - ai
                - nature
    - wukong
        - imagenet_ai_0424_wukong
            - train
                - ai
                - nature
            - val
                - ai
                - nature

"""
import yaml
import os
from pathlib import Path
import sys

def preprocess_genimage(sub_dataset_path, sub_dataset_name):
    gen_real_train = Path(os.path.join(sub_dataset_path, "train", "nature"))
    gen_fake_train = Path(os.path.join(sub_dataset_path, "train", "ai"))
    gen_real_test = Path(os.path.join(sub_dataset_path, "val", "nature"))
    gen_fake_test = Path(os.path.join(sub_dataset_path, "val", "ai"))

    gen_real_train_files = [os.path.join(gen_real_train, f) for f in os.listdir(gen_real_train)]
    gen_fake_train_files = [os.path.join(gen_fake_train, f) for f in os.listdir(gen_fake_train)]
    gen_real_test_files = [os.path.join(gen_real_test, f) for f in os.listdir(gen_real_test)]
    gen_fake_test_files = [os.path.join(gen_fake_test, f) for f in os.listdir(gen_fake_test)]

    json_path = f'./dataset_json/gen_{sub_dataset_name}.json'
    # Create the directory if it does not exist
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, 'w') as json_file:
        import json
        json.dump({
            f"gen_{sub_dataset_name}": {
                "gen_real": {
                    "train": gen_real_train_files,
                    "test": gen_real_test_files
                },
                "gen_fake": {
                    "train": gen_fake_train_files,
                    "test": gen_fake_test_files
                }
            }
        }, json_file, indent=4)

if __name__ == '__main__':
    # from config.yaml load parameters
    yaml_path = './config.yaml'
    
    # open the yaml file
    try:
        with open(yaml_path, 'r') as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        print(f"Configuration file {yaml_path} not found.")
        sys.exit()       
         
    # Get the parameters
    dataset_name = config['preprocess']['dataset_name']['default']
    dataset_root_path = config['preprocess']['dataset_root_path']['default']
    
    # use dataset_name and dataset_root_path to get dataset_path
    dataset_path = Path(os.path.join(dataset_root_path, dataset_name))
    
    ## GenImage
    if dataset_name == "genimage":
        # sub_dataset_names = ["Midjourney", "stable_diffusion_v_1_4", "ADM", "glide", "VQDM", "BigGAN"]
        # sub_folder_names = ["imagenet_midjourney"
        #                     , "imagenet_ai_0419_sdv4"
        #                     , "imagenet_ai_0508_adm"
        #                     , "imagenet_glide"
        #                     , "imagenet_ai_0419_vqdm"
        #                     , "imagenet_ai_0419_biggan"]
        
        
        sub_dataset_names = ["Midjourney", "stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "ADM", "glide", "wukong", "VQDM", "BigGAN"]
        sub_folder_names = ["imagenet_midjourney"
                            , "imagenet_ai_0419_sdv4"
                            , "imagenet_ai_0424_sdv5"
                            , "imagenet_ai_0508_adm"
                            , "imagenet_glide"
                            , "imagenet_ai_0424_wukong"
                            , "imagenet_ai_0419_vqdm"
                            , "imagenet_ai_0419_biggan"]
        sub_dataset_paths = [Path(os.path.join(dataset_path, sub_dataset_name, sub_folder_name)) 
                            for sub_dataset_name, sub_folder_name in zip(sub_dataset_names, sub_folder_names)]
    else:
        raise ValueError(f"Dataset {dataset_name} not recognized")
    
    # Check if dataset path exists
    if not Path(dataset_path).exists():
        print(f"Dataset path does not exist: {dataset_path}")
        sys.exit()
        
    if 'sub_dataset_paths' in globals() and len(sub_dataset_paths) != 0:
        for sub_dataset_path in sub_dataset_paths:
            if not (Path(sub_dataset_path).exists()):
                print(f"Sub-dataset path does not exist: {sub_dataset_path}")
                sys.exit()
        for sub_dataset_path in sub_dataset_paths:
            if dataset_name == "genimage":
                idx = sub_dataset_paths.index(sub_dataset_path)
                sub_dataset_name = sub_dataset_names[idx]
                preprocess_genimage(sub_dataset_path, sub_dataset_name)
    else: 
        print("No sub-dataset paths found or sub-dataset paths are empty.")
        sys.exit()
    print("Preprocessing completed successfully.")