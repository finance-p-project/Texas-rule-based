"""NashPG-inspired fixed-opponent team tournament trainer (virtual chips).

Reference: Yu et al., NashPG, arXiv:2510.18183v3, Eq.12 / Algorithm 4.
PPO inner update + forward KL to a periodically refreshed own-policy anchor.
Unlike the paper, only the learner side updates; the opposing same-mode
snapshot is frozen. This is an adaptation, not a Nash convergence solver.
"""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from random import Random

import torch
from tournament_env import TeamTournament
from tournament_observation import MODES, encode, ALL_IN_THRESHOLD
from tournament_models import TeamModel, hidden_for_capacity
from tournament_rewards import hand_rewards, discounted_returns, reward_mix_for_mode
from opponent_pool import POOL_WEIGHTS, HISTORICAL_WEIGHTS, BLIND_HISTORICAL_WEIGHTS, WARMUP_WEIGHTS, FixedBot, opponent_kind, warmup_kind, HistoricalPool


def frozen(model):
    return copy.deepcopy(model).eval().requires_grad_(False)


def policy_kl(dist, anchor, mask):
    # Categorical.logits are normalized log probabilities; replace illegal
    # entries BEFORE subtraction to avoid (-inf)-(-inf) and NaN gradients.
    a = dist.logits.masked_fill(~mask, 0.0)
    b = anchor.logits.masked_fill(~mask, 0.0)
    return (dist.probs*(a-b)).sum(dim=-1)


def seating_for_seed(seed, seating='fixed'):
    """Independent deterministic team layout; seat order within team stays sorted."""
    if seating == 'fixed':
        return (0, 1, 0, 1, 0, 1)
    if seating != 'random':
        raise ValueError('Unknown seating mode')
    teams = [0, 0, 0, 1, 1, 1]
    Random(seed ^ 0x53454154).shuffle(teams)
    return tuple(teams)


def play(learner, opponent, seed, side=0, sb=5, bb=10, max_hands=2000,
         gamma=.99, collect=True, objective_penalty=0.0, seating='fixed',
         deal_mode='standard', team_metrics=False, reward_mix=None):
    """One complete match; the administrative cap defines a finite horizon."""
    m = TeamTournament(small_blind=sb,big_blind=bb,max_hands=max_hands,
                       seed=seed,dealer=seed%6,teams=seating_for_seed(seed, seating),
                       deal_mode=deal_mode,team_metrics=team_metrics)
    gen = torch.Generator(device='cpu').manual_seed(seed+12345)
    traces, rewards = [], []
    while not m.done:
        obs = m.start_hand()
        while obs is not None:
            p = obs['player']
            own = m.teams[p]==side
            model = learner if own else opponent
            o = encode(m,model.mode)
            a, logp, value = model.choose(o, generator=gen)
            if collect and own:
                traces.append((o,a,logp,value,p,m.hand_number-1))
            obs = m.step(*o.actions[a])
        if collect:
            rewards.append(hand_rewards(m.last_result,learner.mode,m.initial,m.teams,
                                        objective_penalty=objective_penalty, reward_mix=reward_mix))
    samples = []
    if collect:
        returns = [discounted_returns([r[p] for r in rewards],gamma)
                   for p in range(6)]
        for o,a,logp,v,p,h in traces:
            g = returns[p][h]
            samples.append((o,a,logp,v,g,gamma**h))
    own_seats = [p for p in range(6) if m.teams[p]==side]
    actions = [a for a in m.action_log if a['team']==side]
    stats = dict(win=int(m.winner==side),loss=int(m.winner==1-side),
                 truncated=int(m.truncated),hands=m.hand_number,
                 chip_delta=sum(m.stacks[p]-m.initial[p] for p in own_seats),
                 survivors=sum(m.stacks[p]>0 for p in own_seats),
                 decisions=len(actions),all_ins=sum(a['all_in'] for a in actions))
    return samples,stats,m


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


def summarize(rows):
    n=len(rows)
    d={k:sum(r[k] for r in rows)/n for k in
       ('win','loss','truncated','hands','chip_delta','survivors')}
    total=sum(r['decisions'] for r in rows)
    d['decisions']=total
    d['all_in_rate']=sum(r['all_ins'] for r in rows)/max(1,total)
    return d


def evaluate(model, baseline, args):
    rows=[]
    example=None
    for i in range(args.eval_matches):
        _,stats,m=play(model,baseline,2_000_000_000+args.seed*10000+i//2,
                       i%2,args.sb,args.bb,args.max_hands,args.gamma,False,
                       seating=getattr(args, 'seating', 'fixed'))
        rows.append(stats)
        if example is None:
            example=m
    return summarize(rows),example


def append_csv(path,row):
    new=not path.exists()
    with path.open('a',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(args, mode, root):
    out=root/mode
    out.mkdir()
    torch.manual_seed(args.seed)
    capacity=getattr(args, "capacity", "standard")
    reward_mix=getattr(args, "reward_mix", None)
    effective_mix=reward_mix_for_mode(mode, reward_mix)
    model=TeamModel(mode, hidden=hidden_for_capacity(mode, capacity))
    initial=frozen(model)
    opponent=frozen(model)
    anchor=frozen(model)
    torch.manual_seed(args.seed+90000)
    baseline=frozen(TeamModel('A'))
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    (out/'model.json').write_text(json.dumps(dict(**model.describe(), reward_mix=effective_mix),indent=2),encoding='utf8')
    started=time.perf_counter()
    episode=updates=hands=decisions=0
    opp_version=anchor_version=0
    pool_mode=getattr(args, "opponent_pool", "selfplay")
    warmup_pool=getattr(args, "warmup_pool", "initial")
    bots={kind:FixedBot(kind) for kind in ("random", "calling", "heuristic", "aggressive", "passive")}
    selfplay_episode=0
    history=HistoricalPool(getattr(args, "history_size", 8))

    def checkpoint(stage):
        scores,example=evaluate(model,baseline,args)
        append_csv(out/'evaluation.csv',dict(mode=mode,seed=args.seed,stage=stage,
            episodes=episode,updates=updates,train_hands=hands,train_decisions=decisions,
            elapsed_seconds=time.perf_counter()-started,**scores))
        torch.save(dict(mode=mode,hidden=model.hidden,capacity=capacity,reward_mix=effective_mix,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        opponent=opponent.state_dict(),anchor=anchor.state_dict(),
                        episode=episode,updates=updates,opponent_version=opp_version,
                        anchor_version=anchor_version),out/f'checkpoint_{updates:06d}.pt')
        example.save_log(out/f'example_{updates:06d}.json')
        print(mode,stage,'update',updates,'fixed eval win',round(scores['win'],3),
              'unresolved',round(scores['truncated'],3),flush=True)

    checkpoint('initial')
    for stage, count in [('warmup',args.warmup),('selfplay',args.selfplay)]:
        if not count:
            continue
        if stage=='selfplay':
            if pool_mode in ('historical', 'historical-blind') and updates > opp_version:
                history.add(opp_version, opponent)
            opponent=frozen(model)
            opp_version=updates
            anchor=frozen(model)
            anchor_version=updates
        for stage_step in range(count):
            batch=[]
            rows=[]
            for _ in range(args.batch_matches):
                seed=args.seed*1000000+episode
                kind = (opponent_kind(args.seed, selfplay_episode, pool_mode)
                        if stage=="selfplay" else warmup_kind(args.seed, episode, warmup_pool))
                if stage=="selfplay":
                    selfplay_episode+=1
                requested_kind=kind
                selected_version=-1
                if kind == 'historical':
                    selected=history.choose(args.seed, selfplay_episode-1, opp_version)
                    if selected is None:
                        kind='snapshot'
                    else:
                        selected_version,current_opponent=selected
                if kind == 'snapshot':
                    current_opponent=opponent
                    selected_version=opp_version
                elif kind != 'historical':
                    current_opponent=bots[kind]
                samples,stats,m=play(model,current_opponent,seed,episode%2,args.sb,args.bb,
                                     args.max_hands,args.gamma,
                                     objective_penalty=args.objective_penalty,reward_mix=reward_mix,
                                     seating=getattr(args, 'seating', 'fixed'))
                batch.extend(samples)
                rows.append(stats)
                episode+=1
                hands+=stats['hands']
                decisions+=stats['decisions']
                append_csv(out/'matches.csv',dict(mode=mode,seed=args.seed,stage=stage,
                           episode=episode,opponent_version=selected_version,
                            requested_opponent_kind=requested_kind,
                            opponent_kind=kind, match_seed=seed, side=(episode-1)%2,
                           seating_layout=''.join(map(str,m.teams)),**stats))
            metrics=update(model,anchor,optimizer,batch,args.alpha,args.clip,args.epochs,
                           args.minibatch,seed=args.seed+updates)
            updates+=1
            append_csv(out/'train.csv',dict(mode=mode,seed=args.seed,stage=stage,
                episodes=episode,updates=updates,train_hands=hands,train_decisions=decisions,
                elapsed_seconds=time.perf_counter()-started,opponent_version=opp_version,
                anchor_version=anchor_version,**summarize(rows),**metrics))
            if (stage_step+1)%args.anchor_every==0:
                anchor=frozen(model)
                anchor_version=updates
            if stage=='selfplay' and (stage_step+1)%args.opponent_every==0:
                if pool_mode in ('historical', 'historical-blind'):
                    history.add(opp_version, opponent)
                opponent=frozen(model)
                opp_version=updates
            if (stage_step+1)%args.eval_every==0 or stage_step+1==count:
                checkpoint(stage)
    torch.save(dict(mode=mode,hidden=model.hidden,capacity=capacity,reward_mix=effective_mix,model=model.state_dict()),out/'final.pt')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=(*MODES,'all'),default='all')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seating', choices=('fixed','random'), default='fixed')
    p.add_argument('--opponent-pool', choices=('selfplay','mixed','historical','historical-blind'), default='selfplay',
                   help='Opponent pool during selfplay')
    p.add_argument('--warmup-pool', choices=('initial','diverse'), default='initial')
    p.add_argument('--history-size',type=int,default=8)
    p.add_argument('--capacity',choices=('standard','matched'),default='standard')
    p.add_argument('--warmup',type=int,default=2,help='warmup optimizer batches')
    p.add_argument('--selfplay',type=int,default=4,help='selfplay optimizer batches')
    p.add_argument('--batch-matches',type=int,default=4)
    p.add_argument('--eval-matches',type=int,default=4)
    p.add_argument('--eval-every',type=int,default=2)
    p.add_argument('--anchor-every',type=int,default=2)
    p.add_argument('--opponent-every',type=int,default=2)
    p.add_argument('--max-hands',type=int,default=2000)
    p.add_argument('--sb',type=int,default=5)
    p.add_argument('--bb',type=int,default=10)
    p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--objective-penalty',type=float,default=0.0,
                   help='A/B personal bankruptcy, C/D/E/F terminal team defeat')
    p.add_argument('--reward-mix',type=float,default=None,
                   help='Team reward weight in [0,1]; omitted preserves original A-F objectives')
    p.add_argument('--alpha',type=float,default=.2)
    p.add_argument('--clip',type=float,default=.2)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--minibatch',type=int,default=256)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if (min(a.warmup,a.selfplay,a.seed)<0 or a.warmup+a.selfplay==0 or
        min(a.history_size,a.batch_matches,a.eval_matches,a.eval_every,a.anchor_every,a.opponent_every,
            a.max_hands,a.epochs,a.minibatch)<1 or a.eval_matches%2 or
        not math.isfinite(a.objective_penalty) or a.objective_penalty<0 or
        (a.reward_mix is not None and (not math.isfinite(a.reward_mix) or not 0<=a.reward_mix<=1)) or
        not math.isfinite(a.alpha) or a.alpha<0 or not 0<=a.gamma<=1 or not 0<a.clip<1 or a.lr<=0 or
        not 0<a.sb<a.bb):
        p.error('Invalid settings; eval-matches must be even and positive')
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    config=vars(a).copy()
    config['out']=str(a.out)
    config['hidden_by_mode']={m:hidden_for_capacity(m,a.capacity) for m in MODES}
    config['reward_mix_by_mode']={m:reward_mix_for_mode(m,a.reward_mix) for m in MODES}
    config['evaluation_baseline_hidden']=64
    config['all_in_threshold']=ALL_IN_THRESHOLD
    config['opponent_pool_weights']={'selfplay':{'snapshot':1.0}, 'mixed':POOL_WEIGHTS, 'historical':HISTORICAL_WEIGHTS, 'historical-blind':BLIND_HISTORICAL_WEIGHTS}[a.opponent_pool]
    config['warmup_pool_weights']={'snapshot':1.0} if a.warmup_pool=='initial' else WARMUP_WEIGHTS
    config['warmup_pool_schedule']='shuffled blocks of 10; independent RNG' if a.warmup_pool=='diverse' else 'fixed initial policy'
    config['opponent_pool_schedule']='shuffled blocks of 20 selfplay matches; independent RNG'
    config['historical_fallback']='latest snapshot if no strictly older frozen opponent exists'
    config['fixed_bot_version']='v2 (legacy bots unchanged)'
    config['card_blind_bot_family_weights']={'aggressive':[.1,.2,.7], 'passive':[.5,.45,.05]}
    config['card_blind_bot_family_order']=['fold','check_call','raise']
    config['algorithm']='NashPG-inspired fixed-opponent PPO+forward-KL'
    config['torch_version']=str(torch.__version__)
    config['truncation']='finite-horizon zero bootstrap, no declared winner'
    (a.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    for mode in MODES if a.mode=='all' else (a.mode,):
        train(a,mode,a.out)


if __name__=='__main__':
    main()
