import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import pytest
from stochastic_opt.__main__ import demo_bundle
from stochastic_opt.report import make_bundle,save_outputs,render_dashboard
from stochastic_opt.applications.operations import operations_experiment
from stochastic_opt.server import make_server


def test_reports_and_script_boundary(tmp_path):
    case=operations_experiment('inventory',train_size=50,test_size=100)
    case['actions'][0]='</script><script>window.injected=true</script>'
    bundle=make_bundle([case]);save_outputs(bundle,tmp_path)
    restored=json.loads((tmp_path/'results.json').read_text())
    assert restored['cases'][0]['actions'][0]==case['actions'][0]
    html=(tmp_path/'dashboard.html').read_text()
    assert case['actions'][0] not in html
    payload=re.search(r'<script type="application/json" id="stochastic-data">(.*?)</script>',html,re.S).group(1)
    assert json.loads(payload)['cases'][0]['actions'][0]==case['actions'][0]
    assert len(list(csv.DictReader((tmp_path/'summary.csv').open())))==6


@pytest.fixture
def server():
    bundle=make_bundle([operations_experiment('inventory',train_size=50,test_size=100)])
    app=make_server(bundle,0);thread=Thread(target=app.serve_forever,daemon=True);thread.start()
    yield f'http://127.0.0.1:{app.server_port}'
    app.shutdown();app.server_close();thread.join(timeout=3)


def post(base,data,origin=None):
    headers={'Content-Type':'application/json'}
    if origin:headers['Origin']=origin
    return urlopen(Request(base+'/api/run',data=json.dumps(data).encode(),headers=headers),timeout=30)


def test_api_computes_and_serves(server):
    assert json.load(urlopen(server+'/api/health'))['status']=='ok'
    assert 'Decision lab' in urlopen(server).read().decode()
    result=json.load(post(server,dict(kind='capacity',seed=3,samples=50),server))
    assert result['kind']=='capacity' and result['test_size']==2000


@pytest.mark.parametrize('data',[[],{'kind':'unknown'},{'samples':49},{'samples':1001},{'seed':-1},{'cost_bps':501},{'scenario_method':'bad'}])
def test_api_rejects_invalid_requests(server,data):
    with pytest.raises(HTTPError) as exc:post(server,data)
    assert exc.value.code==400


def test_cross_origin_and_unknown_path(server):
    with pytest.raises(HTTPError) as exc:post(server,{},'https://example.org')
    assert exc.value.code==403
    with pytest.raises(HTTPError) as exc:urlopen(server+'/missing')
    assert exc.value.code==404


def test_cli_outputs(tmp_path):
    result=subprocess.run([sys.executable,'-m','stochastic_opt','operations','capacity','--train','50','--test','100','--out',str(tmp_path)],text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert all((tmp_path/n).is_file() for n in ['results.json','summary.csv','dashboard.html'])


def test_master_notebook_tracks_source():
    root=Path(__file__).resolve().parents[1]
    notebook=json.loads((root/'Build_Stochastic_Opt_Step_by_Step.ipynb').read_text())
    for filename,expected in notebook['metadata']['source_sha256'].items():
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==expected,filename
    assert len(list((root/'notebooks').glob('*.ipynb')))==22
