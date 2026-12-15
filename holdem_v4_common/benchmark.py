"""Single-process act timing on local equipment; repeat on official evaluation equipment."""
import argparse,random
from pathlib import Path
from .submission import Submission
from holdem_common.match import Timed
from holdem_common.bots import TightBot
from holdem_common.engine import play_hand,new_deal
from .train import atomic_json,device_info,ENGINE_COMMIT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--decisions',type=int,default=1000)
    a=p.parse_args()
    if a.decisions<1:p.error('positive decisions required')
    model=Submission(a.model);t=Timed(model);bot=TightBot();dr=random.Random(1000);r=(random.Random(1001),random.Random(1002))
    while t.calls<100+a.decisions:play_hand((t,bot),new_deal(dr),r)
    ms=t.mean_ms()
    atomic_json(Path(a.model).with_name(model.mode+'_latency.json'),dict(engine_commit=ENGINE_COMMIT,mean_ms=ms,
          calls=t.calls-100,discarded=100,within_10ms=ms<=10,hardware=device_info(1)))
    print(f'{model.mode}: act mean {ms:.3f} ms (limit 10 ms)')
if __name__=='__main__':main()
