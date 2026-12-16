import torch
from .observation import encode
from .model import model_from_checkpoint

class Policy:
    def __init__(self,model):
        self.model=model
        self.mode=model.mode
        self.share=self.mode in 'BDE'
    @torch.no_grad()
    def choose(self,obs,legal,rng):
        v=encode(obs,legal,self.mode)
        dist,value=self.model(v.local_index,*self.model.tensors(v))
        a=rng.choices(range(4),weights=dist.probs.tolist(),k=1)[0]
        assert legal[a]
        return v,a,float(dist.log_prob(torch.tensor(a)).item()),float(value.item())
    def act(self,obs,legal,rng):
        return self.choose(obs,legal,rng)[1]
