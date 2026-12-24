from dataclasses import asdict,dataclass
from functools import lru_cache
from prediktor_core.inputs.identity import configuration_digest
from prediktor_core.common.exceptions import IntegrityError

@dataclass(frozen=True,slots=True)
class TaskId:
    run:str
    phase:str
    stage:str
    realization:int=0
    year:int=0
    scenario:str='reference'
    variant:str='default'
    def __post_init__(self):
        if any(not isinstance(x,str) or not x.strip() or '\0' in x for x in (self.run,self.phase,self.stage,self.scenario,self.variant)) or any(type(x) is not int or not 0<=x<=2**63-1 for x in (self.realization,self.year)):raise IntegrityError('Invalid task identity')
    @property
    def key(self):return _task_key(self)


@lru_cache(maxsize=32768)
def _task_key(task):
    # Keep a plain Python fget for dataclasses(slots=True) on CPython 3.13.
    return configuration_digest({'schema':1,'task':asdict(task)})


def cache_key(stage,*,inputs,parameters,versions):
    if not versions:raise IntegrityError('Version identity required')
    return configuration_digest({'schema':1,'stage':stage,'inputs':inputs,'parameters':parameters,'versions':versions})
