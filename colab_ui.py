# This file is executed in the Colab kernel after the separate AI worker starts.
from IPython.display import display, Audio
import ipywidgets as W
import threading, time, uuid, html, json
from google.colab import files, output
from checkpoints import atomic_json
output.enable_custom_widget_manager()

layout=W.Layout(width='100%'); style={'description_width':'initial'}
heading=W.HTML('<h2>VoxCPM2 Reader Studio V3.0.2 · Checkpoint & Resume</h2><p>Giọng: <b>'+html.escape(str(INFO['voice']))+'</b> · '+html.escape(INFO['gpu'])+' · '+str(INFO['sample_rate'])+' Hz</p>')
text=W.Textarea(value='',placeholder='Nhập hoặc dán toàn bộ nội dung truyện tại đây…',layout=W.Layout(width='100%',height='240px'))
count=W.HTML('0 ký tự')
text.observe(lambda ch: setattr(count,'value',f"{len(ch['new']):,} ký tự"),names='value')
enabled=W.Checkbox(value=False,description='Bật điều phối diễn đọc',indent=False)
instruction=W.Textarea(value='Warm, expressive Vietnamese audiobook narration. Read with natural phrasing, restrained emotion and a clear rhythm.',placeholder='Nhập chỉ đạo bằng ngôn ngữ tự nhiên (tiếng Việt hoặc tiếng Anh)…',layout=W.Layout(width='100%',height='100px'))
insbox=W.VBox([W.HTML('<b>Chỉ đạo diễn đọc</b>'),instruction,W.HTML('<small>Chỉ đạo là yêu cầu phong cách, không bảo đảm tuân thủ tuyệt đối. Tiếng Anh có thể cho kết quả ổn định hơn.</small>')],layout=W.Layout(width='100%',display='none'))
enabled.observe(lambda ch: setattr(insbox.layout,'display','flex' if ch['new'] else 'none'),names='value')
chunk=W.IntSlider(value=240,min=80,max=600,step=20,description='Ký tự/đoạn',style=style,continuous_update=False)
steps=W.IntSlider(value=20,min=4,max=50,step=1,description='Inference steps',style=style,continuous_update=False)
gap=W.IntSlider(value=150,min=0,max=1000,step=50,description='Nghỉ giữa đoạn (ms)',style=style,continuous_update=False)
seed=W.BoundedIntText(value=42,min=0,max=2**31-1,description='Seed',style=style)
advanced=W.Accordion(children=[W.VBox([chunk,steps,gap,seed])],selected_index=None); advanced.set_title(0,'Cấu hình nâng cao')
submit=W.Button(description='Tạo audio',button_style='primary',icon='play',layout=W.Layout(width='160px'))
download=W.Button(description='Tải audio WAV',icon='download',disabled=True,layout=W.Layout(width='180px'))
progress=W.FloatProgress(value=0,min=0,max=100,description='Tiến trình',style=style,layout=layout)
status=W.HTML('Sẵn sàng.'); timer=W.HTML(''); player=W.Output(layout=layout); log=W.Output(layout=layout)
restore=W.Button(description='Khôi phục nội dung gần nhất',icon='history',layout=W.Layout(width='260px'))
last_job=CHECKPOINT_DIR/'last_job.json'
state={'busy':False,'path':None}; state_lock=threading.Lock()
controls=[text,enabled,instruction,chunk,steps,gap,seed,submit,restore]

def elapsed(s):
    s=max(0,int(s)); return f'{s//3600:02d}:{(s//60)%60:02d}:{s%60:02d}'

def run_job(args, cell_mode=False):
    started=time.monotonic(); finished=threading.Event()
    def tick():
        while not finished.is_set():
            timer.value='Thời gian đã chạy: '+elapsed(time.monotonic()-started)
            finished.wait(1)
    threading.Thread(target=tick,daemon=True).start()
    try:
        if worker_process.poll() is not None: raise RuntimeError('Worker đã dừng. Chạy lại ô nạp model.')
        worker_process.stdin.write(json.dumps(args,ensure_ascii=False)+'\n'); worker_process.stdin.flush()
        while True:
            ev=receive_event(); kind=ev['event']
            if kind=='start': status.value=f"Đã chia văn bản thành {ev['total']} đoạn."
            elif kind=='segment':
                status.value=f"Đang xử lý đoạn {ev['index']}/{ev['total']} (GPU hoặc checkpoint)…"
                if cell_mode: print(status.value,flush=True)
            elif kind=='progress':
                progress.value=100*ev['done']/ev['chars']
                status.value=f"Hoàn tất {ev['index']}/{ev['total']} đoạn · {progress.value:.1f}% · {ev['audio_seconds']:.1f} giây audio"+(' · Khôi phục checkpoint' if ev.get('reused') else '')
                if cell_mode: print(status.value,flush=True)
            elif kind=='result':
                state['path']=ev['path']; progress.value=100; progress.bar_style='success'
                status.value=f"<b>Hoàn thành</b> · {ev['segments']} đoạn · {ev['audio_seconds']:.1f} giây · {ev['sample_rate']} Hz"
                download.disabled=False
                # Avoid embedding arbitrarily large WAV in the notebook.
                p=Path(ev['path'])
                if p.stat().st_size<=25*1024**2: player.append_display_data(Audio(filename=str(p),normalize=False))
                else: log.append_stdout('Audio dài: nhấn Tải audio WAV để nghe toàn bộ.\n')
                log.append_stdout('Đã lưu: '+str(p)+'\n')
                if cell_mode: print('Đã lưu:',p,flush=True)
                break
            elif kind=='error': raise RuntimeError(ev['message'])
    except KeyboardInterrupt:
        if worker_process.poll() is None: worker_process.terminate()
        status.value='Đã dừng. Chạy lại cell cài đặt để tiếp tục từ checkpoint.'
        raise
    except Exception as e:
        progress.bar_style='danger'; status.value='<b>Lỗi:</b> '+html.escape(str(e)); log.append_stdout('Xem nhật ký: '+str(LOG_PATH)+'\n')
        if cell_mode: raise
    finally:
        finished.set(); timer.value='Thời gian xử lý: '+elapsed(time.monotonic()-started)
        with state_lock: state['busy']=False
        for c in controls: c.disabled=False

def on_submit(_, cell_mode=False):
    with state_lock:
        if state['busy']: return
        try:
            chunks=split_text(text.value,chunk.value)
            make_target(chunks[0],instruction.value,enabled.value)
        except Exception as e:
            status.value='<b>Lỗi:</b> '+html.escape(str(e))
            if cell_mode: raise
            return
        state['busy']=True; state['path']=None
    for c in controls: c.disabled=True
    download.disabled=True; progress.value=0; progress.bar_style='info'; status.value='Đang gửi tác vụ…'; timer.value=''; player.clear_output(); log.clear_output()
    args=dict(text=text.value,instruction=instruction.value if enabled.value else '',enabled=enabled.value,chunk_size=chunk.value,steps=steps.value,gap_ms=gap.value,seed=seed.value,output=str(OUTPUT_DIR/(uuid.uuid4().hex+'.wav')),checkpoint_root=str(CHECKPOINT_DIR))
    try:
        atomic_json(last_job,{k:v for k,v in args.items() if k not in ('output','checkpoint_root')})
    except Exception as e:
        with state_lock: state['busy']=False
        for c in controls: c.disabled=False
        status.value='<b>Lỗi lưu tác vụ:</b> '+html.escape(str(e))
        if cell_mode: raise
        return
    if cell_mode: run_job(args,True)
    else: threading.Thread(target=run_job,args=(args,),daemon=True).start()


def run_from_cell(content=None, direction=None):
    """Actual synchronous inference; returns when the job ends, not an idle loop."""
    if state['busy']: raise RuntimeError('Đang có tác vụ chạy.')
    if content is not None: text.value=content
    if direction is not None:
        enabled.value=bool(direction.strip()); instruction.value=direction
    on_submit(None,cell_mode=True)
    return state['path']


def restore_job(_):
    try:
        if state['busy']: return
        a=json.loads(last_job.read_text(encoding='utf-8'))
        text.value=a['text']; enabled.value=a['enabled']; instruction.value=a['instruction']
        chunk.value=a['chunk_size']; steps.value=a['steps']; gap.value=a['gap_ms']; seed.value=a['seed']
        status.value='Đã khôi phục nội dung. Nhấn Tạo audio để tiếp tục; đoạn có checkpoint hợp lệ được tái sử dụng.'
    except Exception as e: status.value='<b>Lỗi:</b> '+html.escape(str(e))


def on_download(_):
    p=state['path']
    if p and Path(p).is_file(): files.download(p)
submit.on_click(on_submit); download.on_click(on_download); restore.on_click(restore_job)
display(W.VBox([heading,W.HTML('<b>Văn bản cần đọc</b>'),text,count,enabled,insbox,advanced,W.HBox([submit,download]),restore,W.HTML('<small>Checkpoint: '+html.escape(str(CHECKPOINT_DIR))+(' · Lưu bền vững nếu Drive đã mount' if PERSISTENT else ' · Cục bộ, mất khi runtime bị xóa')+'</small>'),progress,status,timer,player,log],layout=layout))
