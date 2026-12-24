"""Best-effort, display-only OS samples; never used to determine run liveness."""
import math


def sample(status):
    if status.get('process')!='ACTIVE':return None
    ticket=status.get('ticket') or {};pid=ticket.get('pid');started=ticket.get('started')
    if type(pid) is not int or pid<=0 or not isinstance(started,(int,float)) or not math.isfinite(started):return None
    try:
        import psutil
        root=psutil.Process(pid)
        # Ticket timestamp follows process creation. Reject obvious PID reuse.
        if root.create_time()>started+1:return None
        family=[root,*root.children(recursive=True)];rss=0;count=0
        for p in family:
            try:
                rss+=p.memory_info().rss;count+=1
            except (psutil.Error,OSError):pass
        if not count:return None
        ram=psutil.virtual_memory()
        return {'processes_sampled':count,'process_tree_rss_bytes':rss,'system_ram_percent':ram.percent,
                'system_cpu_percent':psutil.cpu_percent(interval=.1), 'scope':'OS sample; RSS sum can double count shared pages; includes controller/helper processes; CPU is system-wide'}
    except (ImportError,OSError,ValueError):return None
    except Exception: # Optional observation must never prevent status/control.
        return None


def summary(d):
    if not d:return 'OS sample unavailable / no active run'
    try:return f"System CPU {d['system_cpu_percent']:.1f}% · system RAM {d['system_ram_percent']:.1f}% · {d['processes_sampled']} processes sampled · summed RSS {d['process_tree_rss_bytes']/1048576:.1f} MiB (shared pages may be counted twice)"
    except (KeyError,ValueError,TypeError):return 'OS sample unavailable'
