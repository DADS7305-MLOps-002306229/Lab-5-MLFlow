import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from skorch import NeuralNetClassifier
from torch import nn


def make_cnn(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    network = nn.Sequential(
        nn.Unflatten(1, (1, 4)),
        nn.Conv1d(in_channels=1, out_channels=16, kernel_size=2),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(48, 3),
    )
    return make_pipeline(
        StandardScaler(),
        FunctionTransformer(np.asarray, kw_args={"dtype": np.float32}),
        NeuralNetClassifier(
            network,
            criterion=nn.CrossEntropyLoss,
            optimizer=torch.optim.Adam,
            lr=0.01,
            max_epochs=40,
            batch_size=16,
            iterator_train__shuffle=True,
            train_split=None,
            verbose=0,
        ),
    )
