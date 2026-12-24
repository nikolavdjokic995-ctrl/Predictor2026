"""Run only with the selected isolated Python executable, not QGIS Python."""
import sys,os,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prediktor_core.execution.m13_control import main
if __name__=='__main__':
    if os.name=='nt':
        # QProcess redirects output/error; keep these streams and fail closed
        # rather than invoking a visible console or a different interpreter.
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from runtime_selection import validate_running_windows
        validate_running_windows(sys.executable,sys._base_executable,sys.stdout,sys.stderr)
    if len(sys.argv) in (5,6) and sys.argv[1]=='m14':
        from prediktor_m14.__main__ import main as m14_main
        code=m14_main(sys.argv[2:])
        if code==0 and sys.argv[2] in ('check','project','sensitivity'):
            # 1.9: additional outputs; they only read the finished results and never change them
            from prediktor_outputs import main as outputs_main
            outputs_main(sys.argv[2],sys.argv[3],sys.argv[4])
        sys.exit(code)
    if len(sys.argv)==5 and sys.argv[1]=='preflight':
        from preflight import check
        print(json.dumps(check(*sys.argv[2:]),ensure_ascii=True,allow_nan=False))
    elif len(sys.argv)==3 and sys.argv[1]=='status':
        from prediktor_core.execution.m13_control import status
        from telemetry import sample
        result=status(sys.argv[2]);result['gui_telemetry']=sample(result)
        print(json.dumps(result,ensure_ascii=True))
    else:
        main()
