"""Launch the notebook UI after a single bootstrap cell clones this repository."""
import atexit, json, os, runpy, subprocess, sys, uuid
from pathlib import Path


def select_package(repo, relative=''):
    from bundle import discover
    models=(Path(repo)/'models').resolve()
    if relative.strip():
        p=(models/relative.strip()).resolve()
        if not p.is_relative_to(models): raise ValueError('Gói phải nằm trong models/.')
        if not p.exists(): raise FileNotFoundError(p)
        return p
    preferred=models/'narrator'
    if (preferred/'profile.json').is_file() and (preferred/'voice_cache.safetensors').is_file(): return preferred
    candidates=discover(models)
    if len(candidates)!=1:
        raise ValueError('Đặt một ZIP giọng clone hoặc thư mục narrator (profile.json và voice_cache.safetensors) trong models/. Nếu có nhiều giọng, đặt VOX_VOICE. Tìm thấy: '+', '.join(str(x.relative_to(models)) for x in candidates))
    return candidates[0]


def launch(repo, voice_package='', namespace=None):
    repo=Path(repo).resolve()
    if str(repo) not in sys.path: sys.path.insert(0,str(repo))
    from bundle import prepare
    from reader_utils import split_text, make_target
    if namespace is None: namespace={}
    old=namespace.get('_VOX_PROCESS') or namespace.get('_VOX_CLONE_WORKER')
    if old is not None and old.poll() is None:
        old.terminate()
        try: old.wait(timeout=15)
        except subprocess.TimeoutExpired: old.kill(); old.wait()
    root=Path('/content/voxcpm_reader_cache')
    candidate=select_package(repo,voice_package)
    if candidate.is_file() and not __import__('zipfile').is_zipfile(candidate):
        raise ValueError('Gói ZIP chưa hợp lệ. Kiểm tra tải Git LFS hoặc ZIP gốc.')
    work=Path('/content/voxcpm_reader_work'); work.mkdir(exist_ok=True)
    root.mkdir(parents=True,exist_ok=True)
    persistent=os.environ.get('VOX_PERSIST_DIR','').strip()
    storage=Path(persistent).expanduser() if persistent else root
    if persistent.startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        raise RuntimeError('Chưa mount Google Drive. Mount trước hoặc bỏ VOX_PERSIST_DIR.')
    storage.mkdir(parents=True,exist_ok=True)
    outputs=storage/'outputs'; outputs.mkdir(exist_ok=True)
    jobs=storage/'jobs'; jobs.mkdir(exist_ok=True)
    print('Lưu checkpoint:',jobs,flush=True)
    package=work/('package_'+uuid.uuid4().hex)
    meta=prepare(candidate,package)
    print('Đã kiểm tra gói giọng:',meta.get('voice_name','voice'),flush=True)
    print('Nguồn:', 'Model đóng gói' if (package/'base_path.txt').exists() else 'Cache Colab / tự tải model gốc đúng revision nếu thiếu',flush=True)
    setup=runpy.run_path(str(repo/'install_env.py'))
    log_path=work/('worker_'+uuid.uuid4().hex+'.log')
    with log_path.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen([str(setup['AI_PY']),'-u',str(repo/'worker.py'),str(root),str(package)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=f,text=True,encoding='utf-8',bufsize=1,env=setup['AI_ENV'])
    namespace['_VOX_PROCESS']=proc
    def stop():
        if proc.poll() is None: proc.terminate()
    atexit.register(stop)
    def receive_event():
        for line in proc.stdout:
            if line.startswith('VOX_RPC '): return json.loads(line[len('VOX_RPC '):])
            print(line.rstrip(),flush=True)
        raise RuntimeError('Worker đã dừng. Nhật ký:\n'+log_path.read_text(encoding='utf-8',errors='replace')[-6000:])
    print('Đang nạp VoxCPM2. Nhật ký:',log_path,flush=True)
    try:
        info=receive_event()
        if info.get('event')!='ready': raise RuntimeError(str(info))
        ui={'__name__':'voxcpm_reader_ui','INFO':info,'worker_process':proc,'receive_event':receive_event,'LOG_PATH':log_path,'OUTPUT_DIR':outputs,'CHECKPOINT_DIR':jobs,'PERSISTENT':bool(persistent),'Path':Path,'split_text':split_text,'make_target':make_target}
        print('Model sẵn sàng:',info,flush=True)
        exec(compile((repo/'colab_ui.py').read_text(encoding='utf-8'),str(repo/'colab_ui.py'),'exec'),ui)
        return ui
    except BaseException:
        stop(); raise
