import sys,json,traceback
protocol=sys.stdout; sys.stdout=sys.stderr

def send(data):
    protocol.write('VOX_RPC '+json.dumps(data,ensure_ascii=False)+'\n'); protocol.flush()

import os, shutil, tempfile, importlib.metadata, hashlib, inspect
from pathlib import Path
import torch, numpy as np, soundfile as sf
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM
from bundle import metadata, verify_cache
from reader_utils import split_text, make_target
from checkpoints import job_key, write_segment, read_segment

root=Path(sys.argv[1]); package=Path(sys.argv[2]); root.mkdir(parents=True,exist_ok=True)
m=metadata((package/'profile.json').read_bytes())
verify_cache((package/'voice_cache.safetensors').read_bytes(),m)
if importlib.metadata.version('voxcpm')!=m['voxcpm_version']: raise RuntimeError('Sai phiên bản thư viện VoxCPM.')
if not torch.cuda.is_available(): raise RuntimeError('CUDA không khả dụng.')
from base_store import resolve_base, model_issues, runtime_path
base=None
if (package/'base_path.txt').exists():
    candidate=Path((package/'base_path.txt').read_text().strip())
    if not model_issues(candidate):
        base=candidate; source='base_model đóng gói'
    else:
        print('Model trong ZIP thiếu/lỗi, khôi phục revision từ Drive/Hugging Face:',model_issues(candidate),flush=True)
if base is None:
    base=resolve_base(root,m['model_revision']); source='Hugging Face / cache Colab, revision cố định'
    if base.name!=m['model_revision']: raise RuntimeError('Revision model không khớp.')
base=runtime_path(base,torch.cuda.get_device_capability(0)[0]<8)
model=VoxCPM.from_pretrained(str(base),device='cuda',optimize=False,load_denoiser=False)
engine=model.tts_model
features=load_file(str(package/'voice_cache.safetensors'),device='cpu')
if set(features)!={'ref_audio_feat'}: raise ValueError('Sai cấu trúc cache.')
t=features['ref_audio_feat']
if t.ndim!=3 or list(t.shape)!=m.get('cache_shape') or tuple(t.shape[1:])!=(engine.patch_size,engine.audio_vae.latent_dim) or not t.is_floating_point() or not torch.isfinite(t).all() or t.shape[0]==0: raise ValueError('Đặc trưng chất giọng không hợp lệ.')
cache={'mode':'reference','ref_audio_feat':t}
sr=int(engine.sample_rate)
if sr!=int(m['sample_rate']): raise ValueError('Sample rate không khớp hồ sơ.')
send({'event':'ready','voice':m.get('voice_name','voice'),'gpu':torch.cuda.get_device_name(0),'sample_rate':sr,'source':source,'revision':m['model_revision']})

def synth(a):
    chunks=split_text(a['text'],int(a['chunk_size']))
    enabled=bool(a['enabled']); instruction=a['instruction']
    steps=int(a['steps']); gap=int(a['gap_ms']); seed=int(a['seed'])
    if not 4<=steps<=50 or not 0<=gap<=1000 or not 0<=seed<2**31: raise ValueError('Tham số ngoài phạm vi.')
    make_target(chunks[0],instruction,enabled) # validate instruction before creating output
    total=sum(map(len,chunks)); done=0
    path=Path(a['output']); partial=path.with_suffix('.part.wav'); frames=0
    job_dir=Path(a.get('checkpoint_root') or root/'jobs')/job_key(a,m,sr)
    job_dir.mkdir(parents=True,exist_ok=True)
    send({'event':'start','total':len(chunks),'chars':total})
    try:
        with sf.SoundFile(str(partial),mode='w',samplerate=sr,channels=1,subtype='PCM_16',format='WAV') as out:
            for i,chunk in enumerate(chunks):
                target=make_target(chunk,instruction,enabled)
                send({'event':'segment','index':i+1,'total':len(chunks),'done':done,'chars':total})
                segment_path=job_dir/f'{i:08d}.wav'
                wav=read_segment(segment_path,sr)
                reused=wav is not None
                if not reused:
                    torch.manual_seed(seed+i); torch.cuda.manual_seed_all(seed+i)
                    kwargs=dict(target_text=target,prompt_cache=cache,inference_timesteps=steps,cfg_value=2.0,retry_badcase=True)
                    if "seed" in inspect.signature(engine._generate_with_prompt_cache).parameters: kwargs["seed"]=seed+i
                    result=engine.generate_with_prompt_cache(**kwargs)
                    wav=result[0] if isinstance(result,(tuple,list)) else result
                    if torch.is_tensor(wav): wav=wav.detach().float().cpu().numpy()
                    wav=np.asarray(wav,dtype=np.float32).reshape(-1)
                    if not wav.size or not np.isfinite(wav).all(): raise RuntimeError(f'Audio đoạn {i+1} lỗi hoặc rỗng.')
                    write_segment(segment_path,np.clip(wav,-1,1),sr)
                    wav=read_segment(segment_path,sr)
                    if wav is None: raise RuntimeError(f'Không xác minh được checkpoint đoạn {i+1}.')
                if i and gap: out.write(np.zeros(round(sr*gap/1000),dtype=np.float32)); frames+=round(sr*gap/1000)
                out.write(np.clip(wav,-1,1)); frames+=len(wav); out.flush()
                done+=len(chunks[i]); send({'event':'progress','index':i+1,'total':len(chunks),'done':done,'chars':total,'audio_seconds':frames/sr,'reused':reused})
        os.replace(partial,path)
    except Exception:
        partial.unlink(missing_ok=True); raise
    return {'event':'result','path':str(path),'audio_seconds':frames/sr,'segments':len(chunks),'sample_rate':sr}

for line in sys.stdin:
    try:
        a=json.loads(line); send(synth(a))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        if isinstance(exc,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
        send({'event':'error','message':str(exc)})
