import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
