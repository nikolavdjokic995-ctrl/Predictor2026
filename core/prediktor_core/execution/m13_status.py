"""Read-only M1.3 status for a future QGIS adapter. No scientific imports.
Numerical caps are not time percentages; there is deliberately no ETA.
"""
import argparse,json,sqlite3
from pathlib import Path
from prediktor_core.common.exceptions import IntegrityError
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.storage.metadata_codec import decode_metadata

PROTOCOL='m13-status-v1'
SUPPORTED={'m13-integrated-core-i8b2-v1'}

def read_status(root):
    p=Path(root).resolve()/'ledger.sqlite3'
    if not p.is_file():return {'protocol':PROTOCOL,'state':'NOT_INITIALIZED','ETA':None}
    db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=1)
    try:
        db.execute('BEGIN')
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'run_info','tasks','versions','lifecycle'}<=tables:return {'protocol':PROTOCOL,'state':'INITIALIZING','ETA':None}
        row=db.execute('SELECT manifest,digest,schema FROM run_info').fetchone()
        if row is None:raise IntegrityError('Missing run manifest')
        manifest=json.loads(row[0]);
        if configuration_digest(manifest)!=row[1] or manifest.get('protocol') not in SUPPORTED:raise IntegrityError('Incompatible or damaged M1.3 ledger')
        state=db.execute('SELECT state FROM lifecycle WHERE id=1').fetchone()
        if state is None:raise IntegrityError('Missing lifecycle state')
        groups={}
        for stage,status,valid,n in db.execute("SELECT json_extract(identity,'$.stage'),state,valid,count(*) FROM tasks GROUP BY 1,2,3"):
            g=groups.setdefault(stage,{'registered':0,'confirmed':0,'valid':0,'invalid':0,'states':{}});g['registered']+=n;g['states'][status]=g['states'].get(status,0)+n
            if status=='TERMINAL':
                g['confirmed']+=n
                if valid==1:g['valid']+=n
                elif valid==0:g['invalid']+=n
        decisions={}
        for stage,b,raw in db.execute("SELECT json_extract(t.identity,'$.stage'),json_extract(t.identity,'$.realization'),v.metadata FROM tasks t JOIN versions v ON v.id=t.result WHERE t.state='TERMINAL' AND json_extract(t.identity,'$.stage') IN ('quantity_look','adaptive_look','split_selection','split_plan') ORDER BY 2"):
            md=decode_metadata(raw,compact=row[2]==2)
            if stage=='split_selection':decisions[stage]={'eligible':len(md['eligible']),'selected':len(md['selected']),'requested':md['requested']}
            elif stage=='split_plan':decisions[stage]={'years':md['years']}
            elif stage=='quantity_look':decisions[stage]={'n':b,'decision':md['decision']}
            else:decisions[stage]={'n':b,'decision':md['status']}
        settings=manifest['settings'];years=decisions.get('split_plan',{}).get('years',[])
        return {'protocol':PROTOCOL,'methodology':manifest['protocol'],'state':state[0],'phase':manifest['phase'],'ETA':None,'groups':groups,'decisions':decisions,'quantity_cap':settings['B'],'spatial_member_cap':settings['spatial_B'],'spatial_map_cap':settings['spatial_B']*len(years) if years else None,'note':'Registered counts and caps are numerical targets, not time percentages; no process-liveness inference.'}
    finally:db.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run');a=p.parse_args();print(json.dumps(read_status(a.run),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
