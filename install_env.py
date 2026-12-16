import sys, subprocess, shutil, os
from pathlib import Path
print('Python kernel:',sys.version.split()[0],flush=True)
if not shutil.which('nvidia-smi'):
    raise RuntimeError('Chưa thấy NVIDIA GPU. Chọn Runtime → Change runtime type → GPU.')
subprocess.run(['nvidia-smi'],check=True)
if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
    subprocess.check_call(['apt-get','-qq','update'])
    subprocess.check_call(['apt-get','-qq','install','-y','ffmpeg'])
# Kernel chỉ cần giao diện; không cài VoxCPM/torch vào kernel.
subprocess.check_call([sys.executable,'-m','pip','install','-q','uv','ipywidgets>=8,<9','soundfile'])
UV=[sys.executable,'-m','uv']
VENV=Path('/content/voxcpm_py312')
AI_PY=VENV/'bin/python'
AI_ENV=os.environ.copy()
AI_ENV.pop('PYTHONPATH',None); AI_ENV.pop('PYTHONHOME',None)
AI_ENV['PYTHONNOUSERSITE']='1'; AI_ENV['PYTHONUNBUFFERED']='1'
def run_setup(args):
    subprocess.run([str(x) for x in args],env=AI_ENV,check=True)
if not AI_PY.exists():
    run_setup(UV+['python','install','3.12'])
    run_setup(UV+['venv','--python','3.12',VENV])
run_setup([AI_PY,'-c','import sys; assert sys.version_info[:2]==(3,12); print(sys.version)'])
# Cài riêng wheel CUDA, sau đó giữ nguyên các phiên bản khi resolve VoxCPM.
run_setup(UV+['pip','install','--python',AI_PY,'--index-url','https://download.pytorch.org/whl/cu128','torch==2.8.0','torchaudio==2.8.0','torchvision==0.23.0'])
constraints=VENV/'constraints.txt'
constraints.write_text('torch==2.8.0+cu128\ntorchaudio==2.8.0+cu128\ntorchvision==0.23.0+cu128\ntorchcodec==0.7.0\ntransformers>=4.36.2,<5\n')
run_setup(UV+['pip','install','--python',AI_PY,'--constraint',constraints,'voxcpm==2.0.3','torchcodec==0.7.0','soundfile','safetensors','huggingface_hub'])
run_setup(UV+['pip','check','--python',AI_PY])
run_setup([AI_PY,'-c',"import sys,torch,torchaudio; from voxcpm import VoxCPM; assert torch.cuda.is_available(), 'CUDA unavailable'; x=torch.ones(2,device='cuda',dtype=torch.float16); print('AI Python:',sys.version.split()[0], 'Torch:',torch.__version__, 'CUDA:',torch.version.cuda,'GPU:',torch.cuda.get_device_name(0),'FP16:',x.sum().item())"])
print('Môi trường AI sẵn sàng. Không cần restart kernel.')
