"""Validate and repair the shared VoxCPM2 base without touching voice packages."""
import json, os, shutil, re, uuid, struct, tempfile, zipfile
from pathlib import Path
from huggingface_hub import snapshot_download
MODEL_ID = 'openbmb/VoxCPM2'
REQUIRED = ('config.json','tokenizer.json','tokenizer_config.json','audiovae.pth')
WEIGHTS = ('model.safetensors','pytorch_model.bin')

def valid_file(p):
    p=Path(p)
    try:
        size=p.stat().st_size
        if not p.is_file() or size<=0: return False
        with p.open('rb') as f:
            prefix=f.read(128)
            if prefix.startswith(b'version https://git-lfs.github.com/spec/v1'): return False
            if p.suffix=='.safetensors':
                if len(prefix)<8: return False
                n=struct.unpack('<Q',prefix[:8])[0]
                if not 2<=n<=100_000_000 or 8+n>size: return False
                f.seek(8); header=json.loads(f.read(n))
                offsets=[v['data_offsets'] for k,v in header.items() if k!='__metadata__']
                return bool(offsets) and all(0<=a<=b<=size-8-n for a,b in offsets) and max(b for a,b in offsets)==size-8-n
            if p.suffix=='.json':
                f.seek(0); return isinstance(json.load(f),dict)
            if p.suffix in ('.pth','.bin'):
                # Modern torch checkpoints are ZIP containers; check central directory, not all tensors.
                if prefix.startswith(b'PK'): return zipfile.is_zipfile(p)
                return prefix.startswith(b'\x80') and size>1024
            return True
    except (OSError,ValueError,TypeError,KeyError,struct.error,OverflowError): return False

def model_issues(p):
    p=Path(p)
    bad=[n for n in REQUIRED if not valid_file(p/n)]
    if not any(valid_file(p/n) for n in WEIGHTS): bad.append('model.safetensors / pytorch_model.bin')
    return bad

def resolve_base(root, revision):
    root=Path(root); dests=root/'base_models'; dests.mkdir(parents=True,exist_ok=True)
    pin=dests/'selected_revision.txt'
    requested=revision
    if revision=='main' and pin.is_file():
        saved=pin.read_text().strip()
        if re.fullmatch(r'[0-9a-f]{40}',saved): revision=saved
    if re.fullmatch(r'[0-9a-f]{40}',revision):
        dest=dests/revision
        if not model_issues(dest):
            (dest/'.complete').write_text(revision)
            return dest
        print('Model cache thiếu/lỗi:', ', '.join(model_issues(dest)),flush=True)
    local=Path(snapshot_download(MODEL_ID,revision=revision,cache_dir='/content/vox_hf_cache'))
    rev=local.name
    if not re.fullmatch(r'[0-9a-f]{40}',rev) or (re.fullmatch(r'[0-9a-f]{40}',revision) and rev!=revision): raise RuntimeError('Revision tải về không khớp.')
    if model_issues(local):
        print('Cache tải về chưa đầy đủ; tải lại snapshot đúng revision.',flush=True)
        local=Path(snapshot_download(MODEL_ID,revision=rev,cache_dir='/content/vox_hf_cache',force_download=True))
        if local.name!=rev or model_issues(local): raise RuntimeError('Snapshot lỗi: '+', '.join(model_issues(local)))
    dest=dests/rev; dest.mkdir(exist_ok=True)
    (dest/'.complete').unlink(missing_ok=True)
    # Repair only missing/invalid files, never erase the directory or voices.
    for src in local.rglob('*'):
        if not src.is_file(): continue
        dst=dest/src.relative_to(local)
        if src.name=='.complete': continue
        if valid_file(dst) and dst.stat().st_size==src.stat().st_size: continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_name('.'+dst.name+'.partial-'+uuid.uuid4().hex)
        try:
            print('Sao chép / khôi phục:',src.name,flush=True)
            shutil.copyfile(src,tmp)
            if tmp.stat().st_size!=src.stat().st_size: raise IOError('Sao chép thiếu: '+src.name)
            os.replace(tmp,dst)
        finally: tmp.unlink(missing_ok=True)
    if model_issues(dest): raise RuntimeError('Model cache chưa hoàn chỉnh: '+', '.join(model_issues(dest)))
    (dest/'.complete').write_text(rev)
    if requested=='main': pin.write_text(rev)
    return dest

def runtime_path(base,fp16=False):
    base=Path(base)
    if model_issues(base): raise RuntimeError('Model không đầy đủ: '+str(base)+'; '+', '.join(model_issues(base)))
    if not fp16: return base
    runtime=Path(tempfile.mkdtemp(prefix='vox_fp16_'))
    for p in base.iterdir():
        if p.name!='config.json' and p.exists(): (runtime/p.name).symlink_to(p.resolve(strict=True),target_is_directory=p.is_dir())
    config=json.loads((base/'config.json').read_text()); config['dtype']='float16'
    (runtime/'config.json').write_text(json.dumps(config))
    if model_issues(runtime): raise RuntimeError('Lỗi liên kết trọng số runtime: '+', '.join(model_issues(runtime)))
    return runtime
