"""Official PR12 team policy loading a completed common-engine model."""
from .train import VERSION, ENGINE_COMMIT, load_models
import torch
from .adapter import Team
from .features import MODES

class Submission(Team):
    def __init__(self,path):
        data=torch.load(path,map_location='cpu',weights_only=True)
        cfg=data['config']
        if cfg['version']!=VERSION or cfg['engine_commit']!=ENGINE_COMMIT:
            raise ValueError('Not a model trained on the pinned common engine')
        self.mode=data['mode']
        super().__init__(load_models(data['weights']),MODES[self.mode][1],cfg['equity_samples'],False)
