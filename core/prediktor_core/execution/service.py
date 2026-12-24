"""Process entry point for detached local reference runs."""
from pathlib import Path
import faulthandler, json, os, sys, traceback
import psutil
from .ipc import atomic_json


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    supervised=len(args)==2 and args[1]=='--supervised'
    if len(args)!=1 and not supervised:raise SystemExit('Expected private IPC job directory')
    d=Path(args[0]).resolve();p=psutil.Process()
    atomic_json(d/'process.json',{'pid':os.getpid(),'created':p.create_time()})
    code=1
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
        print('Predictor detached service started; pid='+str(os.getpid()), file=sys.stderr, flush=True)
        request=json.loads((d/'request.json').read_text(encoding='utf-8'))
        cli_args=request['argv']
        if not isinstance(cli_args,list) or not cli_args or cli_args[0] not in ('run','resume','sensitivity','postprocess','sensitivity-batch'):raise ValueError('Unexpected service command')
        from prediktor_core.cli import main as run
        print('Predictor CLI imported; entering '+cli_args[0], file=sys.stderr, flush=True)
        code=run(cli_args)
    except Exception:traceback.print_exc()
    finally:atomic_json(d/('worker_result.json' if supervised else 'exit.json'),{'code':code})
    return code

if __name__=='__main__':raise SystemExit(main())
