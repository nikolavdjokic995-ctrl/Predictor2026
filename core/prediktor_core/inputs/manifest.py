"""Export a verified snapshot to a new directory; never modify source rasters."""
from pathlib import Path
import tempfile
import os
import shutil
import json
import numpy as np
from .identity import file_identity
from prediktor_core.common.exceptions import IntegrityError


def export_verification(phases, output):
    output=Path(output).resolve()
    if output.exists(): raise IntegrityError(f'Output directory already exists: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.verification-',dir=output.parent))
    try:
        for phase in phases:
            root=stage/phase.phase; root.mkdir()
            m=phase.manifest(); files={}
            arrays={'calibration_mask':phase.domains.calibration_mask,'simulation_mask':phase.domains.simulation_mask,
                    'initial_lulc_indices':phase.initial_lulc,'no_change':phase.no_change,'transition_allowed':phase.transition_allowed}
            arrays.update({f'rf_mask_{y}':a for y,a in phase.rf_masks})
            arrays.update({f'destination_mask_{i}':a for i,a in phase.destination_masks})
            for name,a in arrays.items():
                p=root/(name+'.npy'); np.save(p,a,allow_pickle=False)
                f=file_identity(p); files[name]={'file':p.name,'sha256':f.sha256,'size_bytes':f.size_bytes,'shape':list(a.shape),'dtype':str(a.dtype)}
            m['arrays']=files
            (root/'manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        if output.exists(): raise IntegrityError(f'Output directory already exists: {output}')
        os.rename(stage,output)
    except OSError as e: raise IntegrityError(f'Cannot export verification: {e}') from e
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return str(output)
