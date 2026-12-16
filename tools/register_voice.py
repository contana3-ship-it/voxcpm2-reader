"""Import an authorized Voice Clone Studio V1.3 ZIP into models/ without executing it."""
import argparse, json, re, shutil, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bundle import metadata, verify_cache, prepare, MAX_CACHE

def register(zip_path, models, name, include_base=False):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name): raise ValueError('Tên giọng: chữ ASCII, số, _ hoặc -, tối đa 64 ký tự.')
    models=Path(models); models.mkdir(parents=True,exist_ok=True); dest=models/name
    if dest.exists(): raise FileExistsError(f'{dest} đã tồn tại; dùng tên khác.')
    zip_path=Path(zip_path)
    with tempfile.TemporaryDirectory(dir=models,prefix='.import_') as temp:
        stage=Path(temp)/'voice'
        if include_base:
            m=prepare(zip_path,stage)
            if not (stage/'base_model').is_dir(): raise ValueError('ZIP không chứa base_model. Bỏ --include-base.')
            (stage/'base_path.txt').unlink(missing_ok=True)
        else:
            with zipfile.ZipFile(zip_path) as z:
                names=z.namelist()
                if len(names)!=len(set(names)): raise ValueError('ZIP có tên file trùng.')
                def read_limited(n,limit):
                    if z.getinfo(n).file_size>limit: raise ValueError(n+' quá lớn.')
                    return z.read(n)
                m=metadata(read_limited('profile.json',100_000)); cache=read_limited('voice_cache.safetensors',MAX_CACHE); verify_cache(cache,m)
            stage.mkdir(); (stage/'voice_cache.safetensors').write_bytes(cache)
            m['includes_base_model']=False
            (stage/'profile.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
        stage.rename(dest)
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip'); p.add_argument('--name',default='narrator'); p.add_argument('--include-base',action='store_true')
    a=p.parse_args(); print('Đã nhập:',register(a.zip,ROOT/'models',a.name,a.include_base))
