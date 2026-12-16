"""Durable per-segment WAV checkpoints. No idle keepalive or artificial GPU work."""
import hashlib, json, os, uuid
from pathlib import Path


def job_key(args, meta, sr):
    # Include all inputs that affect generated samples and joining; ignore output path.
    spec={k:args[k] for k in ('text','instruction','enabled','chunk_size','steps','gap_ms','seed')}
    spec.update(schema=1, model_revision=meta['model_revision'], cache_sha256=meta['cache_sha256'], voxcpm_version=meta['voxcpm_version'], sample_rate=sr)
    return hashlib.sha256(json.dumps(spec,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def write_segment(path, samples, sr):
    import soundfile as sf
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        sf.write(str(temp),samples,sr,format='WAV',subtype='PCM_16')
        with temp.open('rb') as f: os.fsync(f.fileno())
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def read_segment(path, sr):
    import soundfile as sf
    import numpy as np
    try:
        info=sf.info(str(path))
        if info.samplerate!=sr or info.channels!=1 or info.frames<=0 or info.subtype!='PCM_16': return None
        data,rate=sf.read(str(path),dtype='float32')
        # libsndfile can silently report only available frames for a truncated WAV.
        # Canonical PCM_16 payload must be at least this big; check data chunk header too.
        with Path(path).open('rb') as f:
            header=f.read(44)
        if len(header)!=44 or header[36:40]!=b'data': return None
        expected=int.from_bytes(header[40:44],'little')
        if expected!=len(data)*2 or Path(path).stat().st_size<44+expected: return None
        if len(data)!=info.frames or not np.isfinite(data).all(): return None
        return data
    except (OSError,RuntimeError,ValueError): return None
