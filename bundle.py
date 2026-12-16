"""Read Voice Clone Studio V1.3 packages without executing bundled scripts."""
import hashlib, json, re, shutil, stat, zipfile
from pathlib import Path, PurePosixPath

MAX_CACHE = 250 * 1024**2
MAX_BASE = 24 * 1024**3
MODEL_ID = 'openbmb/VoxCPM2'
VERSION = '2.0.3'

def discover(root):
    root = Path(root)
    return sorted(set(p.parent for p in root.rglob('profile.json') if (p.parent/'voice_cache.safetensors').is_file() and '.git' not in p.parts) | set(p for p in root.rglob('*.zip') if '.git' not in p.parts), key=str)

def metadata(raw):
    if len(raw)>100_000: raise ValueError('profile.json quá lớn.')
    m=json.loads(raw)
    if not isinstance(m,dict) or m.get('schema_version')!=1 or m.get('mode')!='reference' or m.get('model_id')!=MODEL_ID or m.get('voxcpm_version')!=VERSION:
        raise ValueError('Gói không tương thích Voice Clone Studio schema 1 / VoxCPM 2.0.3.')
    if not re.fullmatch(r'[a-f0-9]{40}',str(m.get('model_revision',''))): raise ValueError('Revision model phải là mã commit 40 ký tự.')
    if not re.fullmatch(r'[a-f0-9]{64}',str(m.get('cache_sha256',''))): raise ValueError('Thiếu SHA256 cache hợp lệ.')
    return m

def verify_cache(raw,m):
    if not raw or len(raw)>MAX_CACHE or hashlib.sha256(raw).hexdigest()!=m['cache_sha256']:
        raise ValueError('Voice Cache rỗng, quá lớn hoặc SHA256 không khớp.')

def prepare(source,dest):
    source=Path(source).resolve(); dest=Path(dest).resolve()
    if not source.exists(): raise FileNotFoundError(source)
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    try:
        if source.is_dir():
            profile=source/'profile.json'; cache=source/'voice_cache.safetensors'
            if profile.stat().st_size>100_000 or cache.stat().st_size>MAX_CACHE: raise ValueError('Gói quá lớn.')
            raw=profile.read_bytes(); m=metadata(raw); data=cache.read_bytes(); verify_cache(data,m)
            base=source/'base_model'
            if base.is_dir():
                if not (base/'config.json').is_file(): raise ValueError('base_model thiếu config.json.')
                # Directory source: use in place, do not copy many GB.
                (dest/'base_path.txt').write_text(str(base.resolve()),encoding='utf-8')
        else:
            if not zipfile.is_zipfile(source): raise ValueError('Chọn ZIP xuất từ notebook clone hoặc thư mục giọng đã giải nén.')
            with zipfile.ZipFile(source) as z:
                infos=z.infolist(); names=[i.filename for i in infos]
                if len(names)!=len(set(names)): raise ValueError('ZIP chứa tên file trùng.')
                def get(name,limit):
                    i=z.getinfo(name)
                    if i.file_size>limit: raise ValueError(name+' quá lớn.')
                    return z.read(i)
                raw=get('profile.json',100_000); m=metadata(raw)
                data=get('voice_cache.safetensors',MAX_CACHE); verify_cache(data,m)
                members=[i for i in infos if i.filename.startswith('base_model/') and not i.is_dir()]
                if members:
                    total=sum(i.file_size for i in members)
                    if total>MAX_BASE or total+100*1024**2>shutil.disk_usage(dest).free: raise ValueError('Không đủ dung lượng giải nén base_model.')
                    for i in members:
                        p=PurePosixPath(i.filename)
                        if '..' in p.parts or '\\' in i.filename or p.is_absolute() or stat.S_ISLNK(i.external_attr>>16): raise ValueError('Đường dẫn ZIP không an toàn.')
                        out=dest.joinpath(*p.parts); out.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(i) as a, out.open('wb') as b: shutil.copyfileobj(a,b,1024**2)
                    if not (dest/'base_model/config.json').is_file(): raise ValueError('base_model thiếu config.json.')
                    (dest/'base_path.txt').write_text(str(dest/'base_model'),encoding='utf-8')
        if m.get('includes_base_model') and not (dest/'base_path.txt').exists():
            # A cache-only export may retain metadata from the full original ZIP.
            # Cache checksum and pinned revision were already verified above.
            # The worker resolves the official base at that revision when no path exists.
            print('Gói chỉ chứa Voice Cache; sẽ tự tải model gốc đúng revision.', flush=True)
            m['includes_base_model'] = False
            raw = json.dumps(m, ensure_ascii=False, indent=2).encode('utf-8')
        (dest/'profile.json').write_bytes(raw); (dest/'voice_cache.safetensors').write_bytes(data)
        return m
    except Exception:
        shutil.rmtree(dest,ignore_errors=True); raise
