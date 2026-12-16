"""V3.1 durable chapter storage and exports, independent of the GPU model."""
import json, os, re, subprocess, uuid, zipfile, hashlib
from pathlib import Path
from checkpoints import job_key, atomic_json, read_segment, write_segment
from reader_utils import split_text, make_target


def atomic_text(path, text):
    path=Path(path); tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with tmp.open('w',encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)


def title_slug(title):
    s=re.sub(r'[^\w-]+','_',str(title).strip(),flags=re.UNICODE).strip('_-')[:70]
    return s or 'chapter'


def chapter_key(a,m,sr):
    key=job_key(a,m,sr)
    if a.get('adaptive_gap'):
        key=hashlib.sha256((key+':adaptive-gap-v1').encode()).hexdigest()
    return key


def segment_path(folder,i): return Path(folder)/'segments'/f'{i+1:06d}.wav'


def read_manifest(folder): return json.loads((Path(folder)/'manifest.json').read_text(encoding='utf-8'))


def prepare_chapter(a,m,sr,chunks):
    key=chapter_key(a,m,sr)
    title=title_slug(a.get('chapter','chapter'))
    folder=Path(a['chapter_root'])/(title+'_'+key[:16]); folder.mkdir(parents=True,exist_ok=True)
    for sub in ('segments','transcripts'): (folder/sub).mkdir(exist_ok=True)
    params={k:a[k] for k in ('text','instruction','enabled','chunk_size','steps','gap_ms','seed')}
    params.update(chapter=a.get('chapter','chapter'),adaptive_gap=bool(a.get('adaptive_gap')))
    manifest=dict(schema_version=1,job_key=key,title=params['chapter'],voice=m.get('voice_name','voice'),model_revision=m['model_revision'],cache_sha256=m['cache_sha256'],voxcpm_version=m['voxcpm_version'],sample_rate=sr,params=params,segments=[dict(index=i+1,text=t,audio=f'segments/{i+1:06d}.wav',transcript=f'transcripts/{i+1:06d}.txt') for i,t in enumerate(chunks)])
    if (folder/'manifest.json').exists():
        old=read_manifest(folder)
        if old['job_key']!=key or old['segments']!=manifest['segments']: raise ValueError('Manifest không khớp; không ghi đè chương.')
    atomic_text(folder/'original_text.txt',a['text']); atomic_text(folder/'instruction.txt',a['instruction'] if a['enabled'] else '')
    for i,t in enumerate(chunks):
        p=folder/'transcripts'/f'{i+1:06d}.txt'
        if not p.exists() or p.read_text(encoding='utf-8')!=t: atomic_text(p,t)
    atomic_json(folder/'manifest.json',manifest)
    return folder,manifest


def pause_ms(text,base,adaptive):
    if not adaptive or not base: return base
    end=text.rstrip(' \t\n\"\'”’»')[-1:]
    if end in '.!?…': return min(1000,round(base*1.5))
    if end in ',;:': return round(base*.65)
    return round(base*.35)


def assemble(folder,manifest):
    import numpy as np, soundfile as sf
    folder=Path(folder); sr=manifest['sample_rate']; a=manifest['params']; dest=folder/'chapter.wav'; tmp=folder/('chapter.'+uuid.uuid4().hex+'.tmp'); frames=0
    try:
        with sf.SoundFile(str(tmp),mode='w',samplerate=sr,channels=1,subtype='PCM_16',format='WAV') as out:
            for i,s in enumerate(manifest['segments']):
                wav=read_segment(segment_path(folder,i),sr)
                if wav is None: raise RuntimeError(f'Đoạn {i+1} thiếu hoặc hỏng.')
                if i:
                    n=round(sr*pause_ms(manifest['segments'][i-1]['text'],a['gap_ms'],a.get('adaptive_gap'))/1000)
                    if n: out.write(np.zeros(n,dtype=np.float32)); frames+=n
                out.write(wav); frames+=len(wav)
        with tmp.open('rb') as f: os.fsync(f.fileno())
        os.replace(tmp,dest)
    finally: tmp.unlink(missing_ok=True)
    atomic_text(folder/'playlist.m3u','#EXTM3U\n'+''.join(s['audio']+'\n' for s in manifest['segments']))
    return dest,frames/sr


def invalidate_exports(folder):
    for n in ('chapter.wav','chapter.mp3','playlist.m3u','chapter.zip'):
        (Path(folder)/n).unlink(missing_ok=True)


def run_chapter(a,m,sr,render,send):
    """render(target,steps,seed) -> numpy samples. Reuse or regenerate one segment."""
    import numpy as np
    chunks=split_text(a['text'],int(a['chunk_size'])); enabled=bool(a['enabled']); instruction=a['instruction']
    steps=int(a['steps']); gap=int(a['gap_ms']); seed=int(a['seed']); total=sum(map(len,chunks))
    if not 4<=steps<=50 or not 0<=gap<=1000 or not 0<=seed<2**31: raise ValueError('Tham số ngoài phạm vi.')
    make_target(chunks[0],instruction,enabled)
    redo=a.get('redo_index')
    if redo is not None and (type(redo) is not int or not 1<=redo<=len(chunks)): raise ValueError('Đoạn cần tạo lại không hợp lệ.')
    folder,manifest=prepare_chapter(a,m,sr,chunks)
    legacy=Path(a['checkpoint_root'])/job_key(a,m,sr)
    send(dict(event='start',total=len(chunks),chars=total,folder=str(folder)))
    done=0; count=0; seconds=0.; completed=[]
    def progress(state='running'):
        atomic_json(folder/'progress.json',dict(state=state,completed=completed,total=len(chunks),done_chars=done,total_chars=total,audio_seconds=seconds))
    try:
        for i,t in enumerate(chunks):
            p=segment_path(folder,i); wav=read_segment(p,sr); reused=wav is not None
            if wav is None:
                invalidate_exports(folder)
            if wav is None and redo!=i+1:
                wav=read_segment(legacy/f'{i:08d}.wav',sr)
                if wav is not None: write_segment(p,wav,sr); reused=True
            if redo is not None and redo!=i+1 and wav is None: continue
            if wav is None or redo==i+1:
                send(dict(event='segment',index=i+1,total=len(chunks),done=done,chars=total))
                actual_seed=(seed+i+(uuid.uuid4().int%1000000+1 if redo==i+1 else 0))%(2**31)
                data=np.asarray(render(make_target(t,instruction,enabled),steps,actual_seed),dtype=np.float32).reshape(-1)
                if not data.size or not np.isfinite(data).all(): raise RuntimeError(f'Audio đoạn {i+1} lỗi hoặc rỗng.')
                # Remove stale merged exports before replacing a segment; old segment survives render failure.
                invalidate_exports(folder)
                write_segment(p,np.clip(data,-1,1),sr); wav=read_segment(p,sr); reused=False
                if wav is None: raise RuntimeError(f'Không xác minh được đoạn {i+1}.')
            done+=len(t); count+=1; seconds+=len(wav)/sr; completed.append(i+1); progress()
            send(dict(event='progress',index=i+1,total=len(chunks),done=done,chars=total,audio_seconds=seconds,reused=reused,completed=count,folder=str(folder)))
        if count==len(chunks):
            # Reassembly can change the combined WAV: cached optional exports must be refreshed.
            for n in ('chapter.mp3','chapter.zip'): (folder/n).unlink(missing_ok=True)
            path,seconds=assemble(folder,manifest); progress('complete')
            return dict(event='result',path=str(path),folder=str(folder),audio_seconds=seconds,segments=count,sample_rate=sr,complete=True)
        progress('partial')
        return dict(event='result',path=None,folder=str(folder),audio_seconds=seconds,segments=count,sample_rate=sr,complete=False)
    except BaseException:
        progress('interrupted'); raise


def export_mp3(folder):
    folder=Path(folder); src=folder/'chapter.wav'; dst=folder/'chapter.mp3'; tmp=folder/('chapter.'+uuid.uuid4().hex+'.mp3')
    if not src.is_file(): raise RuntimeError('Chưa có WAV hoàn chỉnh.')
    try:
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(src),'-codec:a','libmp3lame','-b:a','128k',str(tmp)],check=True)
        os.replace(tmp,dst)
    finally: tmp.unlink(missing_ok=True)
    return dst


def export_zip(folder):
    folder=Path(folder); dst=folder/'chapter.zip'; tmp=folder/('chapter.'+uuid.uuid4().hex+'.tmp'); sr=read_manifest(folder)['sample_rate']
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for n in ('original_text.txt','instruction.txt','manifest.json','progress.json','playlist.m3u','chapter.wav','chapter.mp3'):
                p=folder/n
                if p.is_file(): z.write(p,n)
            for sub,ext in (('segments','.wav'),('transcripts','.txt')):
                for p in sorted((folder/sub).glob('*'+ext)):
                    if sub=='segments' and read_segment(p,sr) is None: continue
                    z.write(p,p.relative_to(folder).as_posix())
        os.replace(tmp,dst)
    finally: tmp.unlink(missing_ok=True)
    return dst
