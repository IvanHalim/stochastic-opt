"""Bounded, serialized calculations on a loopback-only teaching server."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import threading
from .validation import positive_int
from .applications.finance import finance_experiment,synthetic_history
from .applications.operations import operations_experiment
from .report import render_dashboard


def make_server(bundle,port=8768):
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,body,kind='application/json'):
            encoded=(body if isinstance(body,str) else json.dumps(body,allow_nan=False)).encode()
            self.send_response(status);self.send_header('Content-Type',kind+'; charset=utf-8')
            self.send_header('Content-Length',str(len(encoded)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(encoded)
        def do_GET(self):
            if self.path=='/':self.send(200,render_dashboard(bundle,True),'text/html')
            elif self.path=='/api/health':self.send(200,dict(status='ok'))
            else:self.send(404,dict(error='not found'))
        def do_POST(self):
            if self.path!='/api/run':self.send(404,dict(error='not found'));return
            origins={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}',None}
            if self.headers.get('Origin') not in origins:self.send(403,dict(error='cross-origin request rejected'));return
            if not lock.acquire(False):self.send(409,dict(error='an experiment is already running'));return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 1<=length<=16384:self.send(413,dict(error='request size must be 1–16384 bytes'));return
                data=json.loads(self.rfile.read(length))
                if not isinstance(data,dict):raise ValueError('request must be an object')
                kind=data.get('kind','finance')
                seed=positive_int(data.get('seed',7),'seed',low=0,high=2**32-1)
                samples=positive_int(data.get('samples',300),'training scenarios',low=50,high=1000)
                if kind=='finance':
                    cost=data.get('cost_bps',10)/10000
                    if not 0<=cost<=.05:raise ValueError('cost must be 0–500 basis points per traded unit')
                    case=finance_experiment(synthetic_history(378,seed),seed=seed,lookback=126,scenarios=samples,cost_rate=cost,
                                            scenario_method=data.get('scenario_method','bootstrap'))
                else:case=operations_experiment(kind,seed,samples,2000)
                self.send(200,case)
            except (ValueError,TypeError,KeyError,OverflowError) as exc:self.send(400,dict(error=str(exc)))
            finally:lock.release()
        def log_message(self,*args):pass
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def serve(bundle,port=8768):
    server=make_server(bundle,port)
    print(f'Stochastic Opt → http://127.0.0.1:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
