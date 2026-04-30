# author: Younghun Kim
# email: younghun1664@kaist.ac.kr
# date: 2025-08-08
# description: Abstract Base Class for all types of AIGC datasets.

import os
import json
import yaml
import random
import cv2

import numpy as np
import albumentations as A
from .albu import IsotropicResize
from copy import deepcopy
from PIL import Image

import torch
from torch.utils import data
from torchvision import transforms as T


class AIGCAbstractBaseDataset(data.Dataset):
    """
    Abstract base class for AIGC datasets.
    This class defines the basic structure and methods that all AIGC datasets should implement.
    """

    def __init__(self, config=None, mode='train'):
        """
        Initialize the dataset with a root directory and optional transformations.

        Args:
            root (str): The root directory where the dataset is stored.
            transform (callable, optional): A function/transform to apply to the data.
        """
        self.config = config
        self.mode = mode
        self.image_list = []
        self.label_list = []
        
        if mode == 'train':
            dataset_list = config['train_dataset']
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
        elif mode == 'test':
            one_data = config['test_dataset']
            image_list, label_list = self.collect_img_and_label_for_one_dataset(one_data)
        else:
            raise ValueError(f"Mode {mode} is not supported. Use 'train' or 'test'.")
        
        assert len(image_list)!=0 and len(label_list)!=0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list
        
        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list
        }
        
        self.transform = self.init_data_aug_method()

        
    def init_data_aug_method(self):
        trans = A.Compose([           
            A.HorizontalFlip(p=self.config['data_aug']['flip_prob']),
            A.Rotate(limit=self.config['data_aug']['rotate_limit'], p=self.config['data_aug']['rotate_prob']),
            A.GaussianBlur(blur_limit=self.config['data_aug']['blur_limit'], p=self.config['data_aug']['blur_prob']),
            A.OneOf([                
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_LINEAR, interpolation_up=cv2.INTER_LINEAR),
            ], p = 1),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=self.config['data_aug']['brightness_limit'], contrast_limit=self.config['data_aug']['contrast_limit']),
                A.FancyPCA(),
                A.HueSaturationValue()
            ], p=0.5),
            A.ImageCompression(quality_lower=self.config['data_aug']['quality_lower'], quality_upper=self.config['data_aug']['quality_upper'], p=0.5)
        ], 
            keypoint_params=None
        )
        return trans
    
    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        label_list = []
        image_path_list = []
        
        if not os.path.exists(self.config['dataset_json_folder']):
            raise FileNotFoundError(f"Dataset JSON folder {self.config['dataset_json_folder']} does not exist.")
        
        try:
            with open(os.path.join(self.config['dataset_json_folder'], dataset_name + '.json'), 'r') as f:
                dataset_info = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Error loading dataset JSON file: {e}")
        
        for label in dataset_info[dataset_name]:
            image_paths = dataset_info[dataset_name][label][self.mode]
            label_value = self.config['label_dict'][label] 

            image_path_list.extend(image_paths)
            label_list.extend([label_value]*len(image_paths))
            
        
        shuffled = list(zip(label_list, image_path_list))
        random.shuffle(shuffled)
        label_list, image_path_list = zip(*shuffled)
        
        return image_path_list, label_list
    
    def load_rgb(self, file_path):
        size = self.config['resolution']
        if not file_path[0] == ".":
            file_path = os.path.join(self.config['rgb_dir'], file_path)
        assert os.path.exists(file_path), f"{file_path} does not exist"
        img = cv2.imread(file_path)
        if img is None:
            raise ValueError('Loaded image is None: {}'.format(file_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.config['data_aug_crop']:
            img = self.data_aug_crop(img, self.config['crop_size'], self.mode)
        else:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(np.array(img, dtype=np.uint8))            
    
    def to_tensor(self, img):
        """
        Convert an image to a PyTorch tensor.
        """
        return T.ToTensor()(img)
    
    def normalize(self, img):
        """
        Normalize an image.
        """
        mean = self.config['mean']
        std = self.config['std']
        normalize = T.Normalize(mean=mean, std=std)
        return normalize(img)
    
    def data_aug(self, img, augmentation_seed=None):
        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)
        
        kwarg = {'image': img}
        
        transformed = self.transform(**kwarg)
        
        augmented_img = transformed['image']
        
        if augmentation_seed is not None:
            random.seed()
            np.random.seed()
            
        return augmented_img
    
    def data_aug_crop(self, img, size, mode):
        h, w = img.shape[:2]
        crop_h, crop_w = (size, size) if isinstance(size, int) else size
        
        if mode == 'test' and self.config['backbone_name'] == 'ferret':
            crop_h, crop_w = 256, 256

        # 이미지가 crop size보다 작으면 resize
        if h < crop_h or w < crop_w:
            scale = max(crop_h / h, crop_w / w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            h, w = img.shape[:2]

        if mode == 'train':
            x = random.randint(0, max(0, w - crop_w))
            y = random.randint(0, max(0, h - crop_h))
        else:
            x = (w - crop_w) // 2
            y = (h - crop_h) // 2

        return img[y:y+crop_h, x:x+crop_w]

    def __len__(self):
        assert len(self.image_list) == len(self.label_list), 'Number of images and labels are not equal'
        return len(self.image_list)

    def __getitem__(self, idx, no_norm=False):
        """
        Retrieve a sample from the dataset at the specified index.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            Sample from the dataset.
        """
        image_paths = self.data_dict['image'][idx]
        label = self.data_dict['label'][idx]
        
        if not isinstance(image_paths, list):
            image_paths = [image_paths]
            
        image_tensors = []
        
        for image_path in image_paths:
            try:
                image = self.load_rgb(image_path)
            except Exception as e:
                print(f"Error loading image at index {idx}: {e}")
                return self.__getitem__(0)
            image = np.array(image)
            
            if self.mode == 'train' and self.config['use_data_augmentation']:
                image_trans = self.data_aug(image)
            else:
                image_trans = deepcopy(image)
                
            
            if self.config['data_aug_crop']:
                image_trans = self.data_aug_crop(image, self.config['resolution'], self.mode)
            
            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))

            image_tensors.append(image_trans)
        
        image_tensors = image_tensors[0]
        
        return image_tensors, label

    @staticmethod
    def collate_fn(batch):
        """
        Collate a batch of data points.

        Args:
            batch (list): A list of tuples containing the image tensor, the label tensor,
                        the landmark tensor, and the mask tensor.

        Returns:
            A tuple containing the image tensor, the label tensor, the landmark tensor,
            and the mask tensor.
        """
        # Separate the image, label, landmark, and mask tensors
        images, labels = zip(*batch)
        
        # Stack the image, label, landmark, and mask tensors
        images = torch.stack(images, dim=0)
        labels = torch.LongTensor(labels)
        
        # Create a dictionary of the tensors
        data_dict = {}
        data_dict['image'] = images
        data_dict['label'] = labels
        return data_dict

if __name__ == "__main__":
    with open("/mnt/server13_hard2/younghun/AIGC_Detection_Bench/training/config/detector/univfd.yaml", 'r') as f:
        config = yaml.safe_load(f)
    with open("./training/config/train_config.yaml", 'r') as f:
        train_config = yaml.safe_load(f)
    
    config.update(train_config)
    
    train_set = AIGCAbstractBaseDataset(config=config, mode='train')
    
    train_data_loader = \
        torch.utils.data.DataLoader(
            dataset=train_set,
            batch_size=config['train_batchSize'],
            shuffle=True, 
            num_workers=0,
            collate_fn=train_set.collate_fn,
        )
    from tqdm import tqdm
    for iteration, batch in enumerate(tqdm(train_data_loader)):
        # Here you can process the batch
        # For example, print the shape of the images and labels
        image = batch['image']
        labels = batch['label']
        print(f"Batch {iteration}: Images shape: {image.shape}, Labels shape: {labels.shape}")
        
        # Break after one iteration for demonstration purposes
        if iteration == 0:
            break