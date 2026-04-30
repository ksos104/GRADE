# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30
# description: training code.

import os
import argparse
from os.path import join
import cv2
import random
import datetime
import time
import yaml
from tqdm import tqdm
import numpy as np
from datetime import timedelta
from copy import deepcopy
from PIL import Image as pil_image

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.utils.data
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from optimizor.SAM import SAM
from optimizor.LinearLR import LinearDecayLR
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from trainer.trainer import Trainer
from detectors import DETECTOR
from dataset import *
from metrics.utils import parse_metric_for_print
from logger import create_logger, RankFilter

from timm.optim import create_optimizer_v2

from pathlib import Path

import neptune
import wandb

IS_MAIN_HOST = int(os.environ['RANK']) == 0 if 'RANK' in os.environ else True


parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='training/config/detector/grade.yaml',
                    help='path to detector YAML file')
parser.add_argument("--train_dataset", nargs="+")
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--no-save_ckpt', dest='save_ckpt', action='store_false', default=True)
parser.add_argument('--no-save_feat', dest='save_feat', action='store_false', default=True)
parser.add_argument("--ddp", action='store_true', default=False)
parser.add_argument('--local_rank', type=int, default=0)
parser.add_argument('--task_target', type=str, default="", help='specify the target of current training task')
parser.add_argument('--early_sd', action='store_true', default=False, help='Use SD in an early layer.')

parser.add_argument("--neptune", action='store_true', help="for neptune logging")
parser.add_argument("--tags", type=str, nargs="*", default=[], help="for neptune logging")
parser.add_argument("--memo", type=str, default="", help="for neptune logging")
parser.add_argument('--debug', action='store_true', default=False, help='debug mode with less data')
parser.add_argument('--exp_name', type=str, default="", help='specify the name of current experiment')

parser.add_argument('--resume', help="checkpoint path")

args = parser.parse_args()
if args.ddp:
    args.local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(args.local_rank)


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    if config['cuda']:
        torch.manual_seed(config['manualSeed'])
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_training_data(config):
    if config['dataset_func'] == 'base':
        train_set = AIGCAbstractBaseDataset(
                    config=config,
                    mode='train',
                )
    elif config['dataset_func'] == 'gr':
        train_set = GaussResidualDataset(
                    config=config,
                    mode='train',
                )

    if config['ddp']:
        sampler = DistributedSampler(train_set)
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                num_workers=int(config['workers']),
                collate_fn=train_set.collate_fn,
                sampler=sampler,
                drop_last=True,
            )
    else:
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                shuffle=True,
                num_workers=int(config['workers']),
                collate_fn=train_set.collate_fn,
                drop_last=True,
                )
    return train_data_loader


def prepare_testing_data(config):
    def get_test_data_loader(config, test_name):
        # update the config dictionary with the specific testing dataset
        config = config.copy()  # create a copy of config to avoid altering the original one
        config['test_dataset'] = test_name  # specify the current test dataset
        if config['dataset_func'] == 'base':
            test_set = AIGCAbstractBaseDataset(
                    config=config,
                    mode='test',
            )
        elif config['dataset_func'] == 'gr':
            test_set = GaussResidualDataset(
                    config=config,
                    mode='test',
            )

        if config['ddp']:
            sampler = DistributedSampler(test_set)
            
            test_data_loader = \
                torch.utils.data.DataLoader(
                    dataset=test_set,
                    batch_size=config['test_batchSize'],
                    shuffle=False,
                    num_workers=int(config['workers']),
                    collate_fn=test_set.collate_fn,
                    sampler=sampler,
                    drop_last = True,
                )
        else:
            test_data_loader = \
                torch.utils.data.DataLoader(
                    dataset=test_set,
                    batch_size=config['test_batchSize'],
                    shuffle=False,
                    num_workers=int(config['workers']),
                    collate_fn=test_set.collate_fn,
                    drop_last = True,
                )

        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_optimizer(model, config):
    opt_name = config['optimizer']['type']
    if opt_name == 'sgd':
        optimizer = optim.SGD(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
            weight_decay=config['optimizer'][opt_name]['weight_decay']
        )
        return optimizer
    elif opt_name == 'adam':
        optimizer = optim.Adam(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            weight_decay=config['optimizer'][opt_name]['weight_decay'],
            betas=(config['optimizer'][opt_name]['beta1'], config['optimizer'][opt_name]['beta2']),
            eps=config['optimizer'][opt_name]['eps'],
            amsgrad=config['optimizer'][opt_name]['amsgrad'],
        )
        return optimizer
    elif opt_name == 'sam':
        optimizer = SAM(
            model.parameters(), 
            optim.SGD, 
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
        )
    elif opt_name == 'adamw':
        optimizer = create_optimizer_v2(
            model,
            opt=opt_name,
            lr=config['optimizer'][opt_name]['lr'],
            weight_decay=config['optimizer'][opt_name]['weight_decay'],
        )
    else:
        raise NotImplementedError('Optimizer {} is not implemented'.format(config['optimizer']))
    return optimizer


def choose_scheduler(config, optimizer):
    if config['lr_scheduler'] is None:
        return None

    opt_name = config['optimizer']['type']
    lr = config['optimizer'][opt_name]['lr']

    if config['lr_scheduler'] == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config['lr_step'],
            gamma=config['lr_gamma'],
        )
        return scheduler

    elif config['lr_scheduler'] == 'cosine':
        if config.get('warmup', False):
            warmup_epochs = config.get('warmup_epochs', 10)

            linear_scheduler = LinearLR(
                optimizer,
                start_factor=1e-6 / lr,  # start lr 매우 작게
                total_iters=warmup_epochs
            )

            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=config['nEpochs'] - warmup_epochs,
                eta_min=lr * 0.01,
            )

            scheduler = SequentialLR(
                optimizer,
                schedulers=[linear_scheduler, cosine_scheduler],
                milestones=[warmup_epochs]
            )
            return scheduler
        else:
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=config['nEpochs'],
                eta_min=lr * 0.01,
            )
            return scheduler

    elif config['lr_scheduler'] == 'linear':
        scheduler = LinearDecayLR(
            optimizer,
            config['nEpochs'],
            int(config['nEpochs']/4),
        )
        return scheduler

    else:
        raise NotImplementedError('Scheduler {} is not implemented'.format(config['lr_scheduler']))



def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def load_checkpoint(ckpt_path, model, optimizer, scheduler, logger):
    """Load checkpoint and return the start epoch."""
    ckpt = torch.load(ckpt_path, map_location='cpu')

    # checkpoint가 dict 형태(state + meta)인 경우와 순수 state_dict인 경우를 모두 처리
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model_state = remove_module_prefix(ckpt['model_state_dict'])
        model.load_state_dict(model_state, strict=True)
        if optimizer is not None and 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if scheduler is not None and 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
    else:
        # 순수 state_dict (test.py 방식과 동일)
        model_state = remove_module_prefix(ckpt)
        model.load_state_dict(model_state, strict=True)
        # epoch을 파일명에서 파싱 (e.g. ckpt_epoch_9_best.pth -> 9)
        try:
            start_epoch = int(ckpt_path.split('/')[-1].split('.')[0].split('_')[2]) + 1
        except Exception:
            start_epoch = 0

    logger.info(f'===> Loaded checkpoint from {ckpt_path}, resuming from epoch {start_epoch}')
    return start_epoch


def main():
    # parse options and load config
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)
    with open('./training/config/train_config.yaml', 'r') as f:
        config2 = yaml.safe_load(f)
    if 'label_dict' in config:
        config2['label_dict']=config['label_dict']
    config.update(config2)
    config['local_rank']=args.local_rank
    if config['dry_run']:
        config['nEpochs'] = 0
        config['save_feat']=False
    # If arguments are provided, they will overwrite the yaml settings
    if args.train_dataset:
        config['train_dataset'] = args.train_dataset
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    config['save_ckpt'] = args.save_ckpt
    config['save_feat'] = args.save_feat

    # create logger
    timenow=datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    task_str = f"_{config['task_target']}" if config.get('task_target', None) is not None else ""
    logger_path =  os.path.join(
                config['log_dir'],
                config['model_name'] + task_str + '_' + timenow
            )
    os.makedirs(logger_path, exist_ok=True)
    logger = create_logger(os.path.join(logger_path, 'training.log'))
    if IS_MAIN_HOST:
        logger.info('Save log to {}'.format(logger_path))
    config['ddp']= args.ddp
    # print configuration
    if IS_MAIN_HOST:
        logger.info("--------------- Configuration ---------------")
    params_string = "Parameters: \n"
    for key, value in config.items():
        params_string += "{}: {}".format(key, value) + "\n"
    if IS_MAIN_HOST:
        logger.info(params_string)
        
    ## Shift difference
    config['early_sd'] = args.early_sd

    # init seed
    init_seed(config)
    
    # neptune logging
    if args.neptune and IS_MAIN_HOST:
        if args.debug:
            tag_list = ['debug']
        else:
            tag_list = args.tags
            tag_list.append(config['model_name'])
            tag_list.append(f"TRAIN_{args.train_dataset}")
            tag_list.append(f"TEST_{args.test_dataset}")
            tag_list.append(args.exp_name)
            if args.early_sd:
                tag_list.append("earlySD")
        neptune_run = neptune.init_run(
            project="msson/AIGCDetection",
            api_token="eyJhcGlfYWRkcmVzcyI6Imh0dHBzOi8vYXBwLm5lcHR1bmUuYWkiLCJhcGlfdXJsIjoiaHR0cHM6Ly9hcHAubmVwdHVuZS5haSIsImFwaV9rZXkiOiI4OTQ2MGY0Yi0zMTM2LTQ5ZmEtYjlmOS1lNmQxMTliOTE0MjkifQ==",
            tags=tag_list,
            source_files=["training/train.py", args.detector_path, f"training/detectors/{Path(args.detector_path).stem}_detector.py"]
        )
        neptune_run["memo"] = args.memo
        neptune_run["args"] = args
        neptune_run["config"] = config
        neptune_run["logger_path"] = str(Path(logger_path).absolute())
    else:
        neptune_run = None
    
    # wandb logging
    if config['wandb_logging'] and IS_MAIN_HOST and not args.debug:
        opt_name = config['optimizer']['type']
        wandb_run = wandb.init(
            entity=config['wandb'].get('entity'),
            project=config['wandb'].get('project'),
            name=args.exp_name if args.exp_name else None,
            config={
                'model': config['model_name'],
                'backbone': config.get('backbone_name'),
                'optimizer': opt_name,
                'lr': config['optimizer'][opt_name]['lr'],
            },
        )
        wandb.save(args.detector_path, policy='now')
    else:
        wandb_run = None
        

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True
    if config['ddp']:
        # dist.init_process_group(backend='gloo')
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=30)
        )
        logger.addFilter(RankFilter(0))
    # prepare the training data loader
    train_data_loader = prepare_training_data(config)

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)

    # prepare the model (detector)
    model_class = DETECTOR[config['model_name']]
    model = model_class(config)

    # prepare the optimizer
    optimizer = choose_optimizer(model, config)

    # prepare the scheduler
    scheduler = choose_scheduler(config, optimizer)

    # prepare the metric
    metric_scoring = choose_metric(config)

    # resume from checkpoint if provided
    if args.resume:
        config['start_epoch'] = load_checkpoint(args.resume, model, optimizer, scheduler, logger)

    # prepare the trainer
    trainer = Trainer(config, model, optimizer, scheduler, logger, metric_scoring, time_now=timenow)

    # start training
    # for epoch in range(config['start_epoch'], config['nEpochs'] + 1):
    for epoch in range(config['start_epoch'], config['nEpochs']):
        trainer.model.epoch = epoch
        if args.neptune and IS_MAIN_HOST:
            neptune_run["epoch"].log(epoch)
        if config['wandb_logging'] and IS_MAIN_HOST:
            wandb_run.log({"epoch": epoch})
        best_metric = trainer.train_epoch(
                    epoch=epoch,
                    train_data_loader=train_data_loader,
                    test_data_loaders=test_data_loaders,
                    neptune_run=neptune_run,
                    wandb_run=wandb_run
                )
        
        if scheduler is not None and IS_MAIN_HOST:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            if neptune_run is not None:
                neptune_run["lr"].log(current_lr)
            if config['wandb_logging']:
                wandb_run.log({"lr": current_lr})
        
        if best_metric is not None:
            logger.info(f"===> Epoch[{epoch}] end with testing {metric_scoring}: {parse_metric_for_print(best_metric)}!")
    logger.info("Stop Training on best Testing metric {}".format(parse_metric_for_print(best_metric))) 
    # update
    if 'svdd' in config['model_name']:
        model.update_R(epoch)
    if scheduler is not None:
        scheduler.step()

    # close the tensorboard writers
    for writer in trainer.writers.values():
        writer.close()



if __name__ == '__main__':
    main()
