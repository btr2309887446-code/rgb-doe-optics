from pathlib import Path
import sys,time,subprocess,json,os,datetime
D=Path(__file__).resolve().parent
# Wait for already-running baseline/experiment workers (Windows OS process handles).
import ctypes
from ctypes import wintypes
k=ctypes.WinDLL('kernel32',use_last_error=True); k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE;k.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];k.CloseHandle.argtypes=[wintypes.HANDLE]
if __name__=='__main__':
    handles=[k.OpenProcess(0x100000,False,int(pid)) for pid in sys.argv[1:]]
    with (D/'runner.log').open('a',encoding='utf8',buffering=1) as log:
        print('Supervisor PID',os.getpid(),'; waiting for existing workers',sys.argv[1:],file=log)
        for h in handles:
            if h:k.WaitForSingleObject(h,0xffffffff);k.CloseHandle(h)
        # Resume only if previous worker stopped without writing its completion audit.
        cmds=([] if (D/'summary.json').is_file() else ['experiment.py'])+['report.py'];rc=0
        for name in cmds:
            rc=subprocess.call([sys.executable,'-B','-u',str(D/name)],cwd=D,stdout=log,stderr=log)
            if rc:break
        print('Exit code',rc,file=log);(D/'exit.json').write_text(json.dumps({'returncode':rc,'last_script':name}),encoding='utf8')
