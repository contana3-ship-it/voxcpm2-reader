"""Run inside the Colab notebook via %run -i /content/voxcpm2-reader/install.py."""
import os, sys, shutil, subprocess, runpy
from pathlib import Path

REPO = Path(__file__).resolve().parent

def lfs_pointers(repo):
    models = Path(repo)/'models'
    for f in models.rglob('*'):
        if f.is_file() and f.suffix in {'.zip','.safetensors','.pth','.bin'}:
            with f.open('rb') as stream:
                if stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
                    yield f

def hydrate(repo):
    if not list(lfs_pointers(repo)): return
    if not shutil.which('git-lfs'):
        subprocess.run(['apt-get','-qq','update'],check=True)
        subprocess.run(['apt-get','-qq','install','-y','git-lfs'],check=True)
    subprocess.run(['git','-C',str(repo),'lfs','install','--local'],check=True)
    subprocess.run(['git','-C',str(repo),'lfs','pull'],check=True)
    missing=list(lfs_pointers(repo))
    if missing: raise RuntimeError('Git LFS chưa tải đủ: '+', '.join(str(p) for p in missing))

def main(namespace):
    if not shutil.which('nvidia-smi'):
        raise RuntimeError('Chọn Runtime > Change runtime type > T4 GPU rồi chạy lại.')
    subprocess.run(['nvidia-smi','-L'],check=True)
    hydrate(REPO)
    sys.path.insert(0,str(REPO))
    for name in ('bundle','reader_utils','launch_colab','checkpoints','audiobook'):
        sys.modules.pop(name,None)
    launcher=runpy.run_path(str(REPO/'launch_colab.py'))
    return launcher['launch'](REPO,os.environ.get('VOX_VOICE',''),namespace)

if __name__=='__main__':
    VOX_UI=main(globals())
