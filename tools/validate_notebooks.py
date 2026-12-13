"""Execute notebooks in fresh Jupyter kernels; standalone master masks package imports."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import subprocess
import time
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
MASTER=ROOT/'Build_Stochastic_Opt_Step_by_Step.ipynb'


def run_jupyter(path,cwd,mode,write=False):
    notebook=nbformat.read(path,as_version=4)
    for cell in notebook.cells:
        if cell.cell_type=='code':
            cell.execution_count=None
            cell.outputs=[]
    expected=sum(c.cell_type=='code' for c in notebook.cells)
    if mode=='standalone':
        notebook.cells.insert(0,nbformat.v4.new_code_cell("import sys\nsys.modules['stochastic_opt']=None"))
    start=time.perf_counter()
    client=NotebookClient(notebook,timeout=180,kernel_name=os.environ.get('STOCHASTIC_KERNEL','python3'),resources={'metadata':{'path':str(cwd)}})
    client.execute()
    if mode=='standalone':notebook.cells.pop(0)
    code=[c for c in notebook.cells if c.cell_type=='code']
    assert len(code)==expected and all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    if path==MASTER:
        outputs='\n'.join(str(o.get('text','')) for c in code for o in c.outputs)
        assert ('Standalone notebook:' if mode=='standalone' else 'Package cross-check passed.') in outputs
    nbformat.validate(notebook)
    if write:nbformat.write(notebook,path)
    return dict(notebook=path.name,mode=mode,status='passed',code_cells=expected,
                svg_outputs=sum('image/svg+xml' in o.get('data',{}) for c in code for o in c.outputs),
                seconds=round(time.perf_counter()-start,2),execution='fresh Jupyter kernel via nbclient')


def run_ipython(path,mode,write=False):
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    if mode=='standalone':sys.modules['stochastic_opt']=None
    notebook=nbformat.read(path,as_version=4)
    shell=InteractiveShell.instance();start=time.perf_counter();count=0;logs=[]
    for index,cell in enumerate(notebook.cells):
        if cell.cell_type!='code':continue
        with capture_output() as captured:result=shell.run_cell(cell.source,store_history=True)
        error=result.error_before_exec or result.error_in_exec
        if error:raise RuntimeError(f'{path.name} cell {index+1}: {error}\n{captured.stdout}\n{captured.stderr}')
        count+=1;cell.execution_count=count;cell.outputs=[]
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value:cell.outputs.append(nbformat.v4.new_output('stream',name=name,text=value));logs.append(value)
        for output in captured.outputs:cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    if path==MASTER:
        assert ('Standalone notebook:' if mode=='standalone' else 'Package cross-check passed.') in '\n'.join(logs)
        assert shell.user_ns['START_LOCAL_APP'] is False
    nbformat.validate(notebook)
    if write:nbformat.write(notebook,path)
    return dict(notebook=path.name,mode=mode,status='passed',code_cells=count,
                svg_outputs=sum('image/svg+xml' in o.get('data',{}) for c in notebook.cells if c.cell_type=='code' for o in c.outputs),
                seconds=round(time.perf_counter()-start,2),execution='fresh IPython process; Jupyter kernel transport not exercised')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-outputs',action='store_true');parser.add_argument('--master-only',action='store_true')
    parser.add_argument('--engine',choices=['jupyter','ipython'],default='jupyter')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--mode',default='project',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(run_ipython(args.worker,args.mode,args.write_outputs)));return
    records=[]
    with tempfile.TemporaryDirectory(prefix='stochastic_standalone_') as temporary:
        jobs=[(MASTER,ROOT,'project'),(MASTER,Path(temporary),'standalone')]
        if not args.master_only:jobs += [(p,ROOT/'notebooks','focused') for p in sorted((ROOT/'notebooks').glob('*.ipynb'))]
        for path,cwd,mode in jobs:
            write=args.write_outputs and mode!='standalone'
            if args.engine=='jupyter':record=run_jupyter(path,cwd,mode,write)
            else:
                command=[sys.executable,str(Path(__file__).resolve()),'--worker',str(path),'--mode',mode]
                if write:command.append('--write-outputs')
                process=subprocess.run(command,cwd=cwd,text=True,capture_output=True,timeout=180)
                if process.returncode:raise RuntimeError(process.stdout+'\n'+process.stderr)
                record=json.loads(process.stdout.strip().splitlines()[-1])
            records.append(record);print(json.dumps(record),flush=True)
    (ROOT/'benchmarks/notebook_validation.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
