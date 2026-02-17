import torch
import pytest
from src.model import get_model
from src.config import Config

@pytest.mark.skipif(not torch.cuda.is_available() and not torch.backends.mps.is_available() and not hasattr(torch, 'cpu'), reason="Torch not available")
def test_simple_cnn_output_shape():
    model = get_model('simple', num_classes=2)
    dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
    output = model(dummy_input)
    assert output.shape == (1, 2)

@pytest.mark.skipif(not torch.cuda.is_available() and not torch.backends.mps.is_available() and not hasattr(torch, 'cpu'), reason="Torch not available")
def test_resnet_output_shape():
    model = get_model('resnet', num_classes=2, feature_extract=True)
    dummy_input = torch.randn(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
    output = model(dummy_input)
    assert output.shape == (1, 2)
