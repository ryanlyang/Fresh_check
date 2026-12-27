"""Whole process-tree accounting, including children created by worker threads."""
import os
from pathlib import Path
from part_ev_reference_frames.diagnostics import memory as native_memory


def memory():
    row=native_memory();owner=os.getpid();pending=[owner];seen=set();records=[]
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);root=Path('/proc')/str(pid)
        try:
            item={'pid':pid}
            for line in (root/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):name,value,*_=line.split();item[name.rstrip(':')]=int(value)*1024
                elif line.startswith('Threads:'):item['threads']=int(line.split()[1])
            stat=(root/'stat').read_text().split(') ',1)[1].split()
            item['cpu_seconds']=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK');records.append(item)
            for task in (root/'task').glob('*'):
                try:pending.extend(int(p) for p in (task/'children').read_text().split())
                except ProcessLookupError:
                    # A non-owner task can exit independently of its process.
                    if pid==owner and task.name==str(owner):raise
                except (FileNotFoundError,PermissionError):pass
        except ProcessLookupError:
            if pid==owner:raise
        except (FileNotFoundError,PermissionError):pass
    row.update(processes=records,process_tree_rss=sum(r.get('VmRSS',0) for r in records),
        process_tree_hwm_sum=sum(r.get('VmHWM',0) for r in records),process_tree_threads=sum(r.get('threads',0) for r in records),
        process_tree_cpu_seconds=sum(r.get('cpu_seconds',0) for r in records))
    return row
