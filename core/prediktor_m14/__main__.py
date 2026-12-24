"""python -m prediktor_m14 verify|check|project|sensitivity PROJECT.json OUT_DIR [PLAN.json]"""
import sys, json, warnings
def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) not in (3, 4) or a[0] not in ('verify', 'check', 'project', 'sensitivity'):
        print(__doc__); return 2
    warnings.filterwarnings('ignore')
    from .pipeline import run_check, run_project
    from .sensitivity import run_sensitivity
    plan = json.load(open(a[3], encoding='utf-8')) if len(a) == 4 else {}
    if a[0] == 'verify':
        from .pipeline import verify_inputs
        rep = verify_inputs(a[1], a[2])
    elif a[0] == 'sensitivity':
        fam = tuple(plan.pop('families', ['predictors', 'calibration'])); rep = run_sensitivity(a[1], a[2], plan, fam)
    else:
        rep = (run_check if a[0] == 'check' else run_project)(a[1], a[2], plan)
    print(json.dumps({'mode': a[0], 'summary': rep.get('summary'), 'status': rep.get('status', rep.get('verdict')), 'out': a[2]}, ensure_ascii=True, default=str))
    return 0
if __name__ == '__main__':
    sys.exit(main())
