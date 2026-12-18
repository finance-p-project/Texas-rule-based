"""Local-only browser observer using the SAME engine as training. No updates to weights."""
import argparse,json,random,webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import torch
from train import load_models,seats,MODES
from engine import play,RuleBot
ROOT=Path(__file__).resolve().parent;RESULTS=ROOT/'ppo_results';CACHE={}
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def load(seed,mode):
    if mode=='fixed':return [RuleBot()]*3,None
    if mode not in MODES:raise ValueError('unknown mode')
    p=RESULTS/f'seed_{int(seed)}'/f'{mode}_model.pt'
    if not p.exists():raise ValueError('해당 모델의 학습이 아직 완료되지 않았습니다.')
    key=(str(p),p.stat().st_mtime_ns)
    if key not in CACHE:
        d=torch.load(p,map_location='cpu',weights_only=False);CACHE[key]=(load_models(d['weights']),d['config'])
    return CACHE[key]
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u=urlparse(self.path);q={k:v[0] for k,v in parse_qs(u.query).items()}
        try:
            if u.path=='/':return self.send_data((ROOT/'arena.html').read_bytes(),'text/html; charset=utf-8')
            if u.path=='/api/status':
                progress=[read(p) for p in RESULTS.glob('seed_*/*_progress.json')];evaluation=[read(p) for p in RESULTS.glob('seed_*/evaluation.json')];models=[{'seed':int(p.parent.name[5:]),'mode':p.name[0]} for p in RESULTS.glob('seed_*/*_model.pt')];return self.send_json({'progress':progress,'evaluation':evaluation,'models':models})
            if u.path=='/api/hand':
                a=q.get('a','A');b=q.get('b','B');ma,ca=load(q.get('sa','42'),a);mb,cb=load(q.get('sb','42'),b);samples=(ca or cb or {'equity_samples':8})['equity_samples'];seed=int(q.get('seed','1'))
                r=play(seats(ma)+seats(mb),[MODES.get(a,(False,False))[1]]*3+[MODES.get(b,(False,False))[1]]*3,random.Random(seed),random.Random(seed+1234567),samples,trace=True)
                return self.send_json({k:r[k] for k in ('profit','holes','board','events','pots','order','folded')})
            self.send_error(404)
        except Exception as e:self.send_json({'error':str(e)},400)
    def send_json(self,o,status=200):self.send_data(json.dumps(o,ensure_ascii=False).encode(),'application/json; charset=utf-8',status)
    def send_data(self,b,ctype,status=200):self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(RESULTS));ap.add_argument('--port',type=int,default=8765);ap.add_argument('--no-browser',action='store_true');args=ap.parse_args();RESULTS=Path(args.out).resolve();url=f'http://127.0.0.1:{args.port}';server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);print(url,flush=True)
    if not args.no_browser:webbrowser.open(url)
    server.serve_forever()
