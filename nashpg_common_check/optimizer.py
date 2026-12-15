import copy
import torch

def frozen(model):
    return copy.deepcopy(model).eval().requires_grad_(False)

def policy_kl(dist, anchor, mask):
    # Categorical.logits are normalized log probabilities; replace illegal
    # entries BEFORE subtraction to avoid (-inf)-(-inf) and NaN gradients.
    a = dist.logits.masked_fill(~mask, 0.0)
    b = anchor.logits.masked_fill(~mask, 0.0)
    return (dist.probs*(a-b)).sum(dim=-1)

def update(model, anchor, optimizer, samples, alpha=.2, clip=.2, epochs=4,
           minibatch=256, entropy_coef=.01, value_coef=.5, seed=0):
    """PPO surrogate minus KL(anchor), with fixed on-policy sampled states."""
    if not samples:
        raise ValueError('No learner decisions collected')
    if alpha<0 or minibatch<1 or epochs<1:
        raise ValueError('Invalid update configuration')
    gen = torch.Generator().manual_seed(seed)
    local = torch.tensor([x[0].local for x in samples],dtype=torch.float32)
    central = torch.tensor([x[0].central for x in samples],dtype=torch.float32)
    mask = torch.tensor([x[0].mask for x in samples],dtype=torch.bool)
    index = torch.tensor([x[0].local_index for x in samples])
    actions = torch.tensor([x[1] for x in samples])
    old = torch.tensor([x[2] for x in samples],dtype=torch.float32)
    target = torch.tensor([x[4] for x in samples],dtype=torch.float32)
    adv = target-torch.tensor([x[3] for x in samples],dtype=torch.float32)
    # Normalize per independent actor; singleton batches retain raw advantage.
    for i in range(3):
        select = index==i
        if select.sum()>1:
            v = adv[select]
            adv[select]=(v-v.mean())/(v.std(unbiased=False)+1e-8)
    weight = torch.tensor([x[5] for x in samples],dtype=torch.float32)
    metrics = {k:0.0 for k in ('policy_loss','value_loss','entropy','anchor_kl',
                              'approx_old_kl','clip_fraction','grad_norm','total_loss')}
    n = 0
    for _ in range(epochs):
        for ids in torch.randperm(len(samples),generator=gen).split(minibatch):
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for i in range(3):
                j = ids[index[ids]==i]
                if not len(j):
                    continue
                dist,v = model(i,local[j],central[j],mask[j])
                with torch.no_grad():
                    ref,_ = anchor(i,local[j],central[j],mask[j])
                logp = dist.log_prob(actions[j])
                logratio = logp-old[j]
                ratio = logratio.exp()
                policy = -torch.minimum(ratio*adv[j],ratio.clamp(1-clip,1+clip)*adv[j])
                value = (v-target[j]).square()
                kl = policy_kl(dist,ref,mask[j])
                ent = dist.entropy()
                # gamma^hand discounts decision contributions from match start.
                objective = weight[j]*(policy+value_coef*value+alpha*kl-entropy_coef*ent)
                loss = loss+objective.sum()/len(ids)
                for key, vec in [('policy_loss',policy),('value_loss',value),
                                 ('entropy',ent),('anchor_kl',kl),
                                 ('approx_old_kl',ratio-1-logratio),
                                 ('clip_fraction',(abs(ratio-1)>clip).float())]:
                    metrics[key]+=float(vec.detach().sum())
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite objective')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,
                                                  error_if_nonfinite=True)
            optimizer.step()
            metrics['grad_norm']+=float(norm)*len(ids)
            metrics['total_loss']+=float(loss.detach())*len(ids)
            n+=len(ids)
    return {k:v/n for k,v in metrics.items()}
