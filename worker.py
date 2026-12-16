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
send({'event':'ready','voice':m.get('voice_name','voice'),'gpu':torch.cuda.get_device_name(0),'sample_rate':sr,'source':source,'revision':m['model_revision'],'cache_sha256':m['cache_sha256']})

from audiobook import run_chapter

def render(target,steps,seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kwargs=dict(target_text=target,prompt_cache=cache,inference_timesteps=steps,cfg_value=2.0,retry_badcase=True)
    if "seed" in inspect.signature(engine._generate_with_prompt_cache).parameters: kwargs["seed"]=seed
    result=engine.generate_with_prompt_cache(**kwargs)
    wav=result[0] if isinstance(result,(tuple,list)) else result
    if torch.is_tensor(wav): wav=wav.detach().float().cpu().numpy()
    return wav

def synth(a):
    return run_chapter(a,m,sr,render,send)

for line in sys.stdin:
    try:
        a=json.loads(line); send(synth(a))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        if isinstance(exc,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
        send({'event':'error','message':str(exc)})
