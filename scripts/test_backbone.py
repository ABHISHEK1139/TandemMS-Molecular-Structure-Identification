import sys
from pathlib import Path
import torch
sys.path.append('vendor/DreaMS')

import dreams
import dreams.models
import dreams.models.dreams
import dreams.models.dreams.dreams
import dreams.utils
import dreams.utils.spectra
import dreams.utils.data
import dreams.utils.dformats
import dreams.utils.mols
import dreams.utils.io

# Alias the entire msml namespace to dreams to handle legacy checkpoints
class MSMLAliasHandler:
    def __init__(self, target_module):
        self.target = target_module
    def __getattr__(self, name):
        return getattr(self.target, name)

sys.modules['msml'] = dreams
sys.modules['msml.models'] = dreams.models
sys.modules['msml.models.dreams'] = dreams.models.dreams
sys.modules['msml.models.dreams.dreams'] = dreams.models.dreams.dreams
sys.modules['msml.utils'] = dreams.utils
sys.modules['msml.utils.spectra'] = dreams.utils.spectra
sys.modules['msml.utils.data'] = dreams.utils.data
sys.modules['msml.utils.dformats'] = dreams.utils.dformats
sys.modules['msml.utils.mols'] = dreams.utils.mols
sys.modules['msml.utils.io'] = dreams.utils.io

from dreams.api import PreTrainedModel, DreaMSModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Loading ssl_model.ckpt on", device)
model = PreTrainedModel.from_ckpt(
    Path('vendor/DreaMS/dreams/models/pretrained/ssl_model.ckpt'),
    DreaMSModel,
    n_highest_peaks=100
)
print("Backbone loaded successfully!")
