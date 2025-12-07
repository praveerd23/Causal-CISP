import torch

def flatten_cifar(data):
    return data.view(data.size(0), -1)