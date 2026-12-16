# This file is executed in the Colab kernel after the separate AI worker starts.
from IPython.display import display, Audio
import ipywidgets as W
import threading, time, uuid, html, json
from google.colab import files, output
from checkpoints import atomic_json
from audiobook import read_manifest, segment_path, export_mp3, export_zip
from checkpoints import read_segment
output.enable_custom_widget_manager()

layout=W.Layout(width='100%'); style={'description_width':'initial'}
heading=W.HTML('<h2>VoxCPM2 Reader Studio V3.1 · Segmented Audiobook</h2><p>Giọng: <b>'+html.escape(str(INFO['voice']))+'</b> · '+html.escape(INFO['gpu'])+' · '+str(INFO['sample_rate'])+' Hz</p>')
text=W.Textarea(value='',placeholder='Nhập hoặc dán toàn bộ nội dung truyện tại đây…',layout=W.Layout(width='100%',height='240px'))
chapter=W.Text(value='chapter_001',description='Tên chương',style=style,layout=layout)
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
adaptive=W.Checkbox(value=False,description='Khoảng nghỉ theo dấu câu',indent=False)
advanced=W.Accordion(children=[W.VBox([chunk,steps,gap,seed,adaptive])],selected_index=None); advanced.set_title(0,'Cấu hình nâng cao')
submit=W.Button(description='Tạo audio',button_style='primary',icon='play',layout=W.Layout(width='160px'))
download=W.Button(description='Tải audio WAV',icon='download',disabled=True,layout=W.Layout(width='180px'))
progress=W.FloatProgress(value=0,min=0,max=100,description='Tiến trình',style=style,layout=layout)
status=W.HTML('Sẵn sàng.'); timer=W.HTML(''); player=W.Output(layout=layout); log=W.Output(layout=layout)
restore=W.Button(description='Khôi phục nội dung gần nhất',icon='history',layout=W.Layout(width='260px'))
last_job=CHECKPOINT_DIR/'last_job.json'
state={'busy':False,'path':None,'folder':None,'args':None}; state_lock=threading.Lock()
selector=W.Dropdown(options=[],description='Phân đoạn',style=style,layout=layout)
segment_text=W.Textarea(value='',disabled=True,layout=W.Layout(width='100%',height='95px'))
listen_segment=W.Button(description='Nghe đoạn',icon='play',disabled=True)
get_segment=W.Button(description='Tải đoạn WAV',icon='download',disabled=True)
redo_segment=W.Button(description='Tạo lại đoạn',icon='refresh',disabled=True,button_style='warning')
mp3=W.Button(description='Xuất MP3',icon='download',disabled=True)
zip_button=W.Button(description='Tải ZIP chương',icon='archive',disabled=True)
playlist=W.Button(description='Tải M3U',icon='list',disabled=True)
refresh_chapters=W.Button(description='Mở chương đã lưu',icon='folder-open')
chapters=W.Dropdown(options=[],description='Chương đã lưu',style=style,layout=layout)
open_chapter=W.Button(description='Nạp chương',icon='folder-open')
segment_player=W.Output(layout=layout)
folder_label=W.HTML('')
controls=[chapter,text,enabled,instruction,chunk,steps,gap,seed,adaptive,submit,restore,refresh_chapters,chapters,open_chapter]

def update_buttons():
    busy=state['busy']; folder=state['folder']; n=selector.value
    has=bool(folder and n is not None and segment_path(folder,n-1).is_file())
    for b in (listen_segment,get_segment,redo_segment): b.disabled=busy or not has
    ready=bool(folder and (Path(folder)/'chapter.wav').is_file())
    download.disabled=mp3.disabled=busy or not ready
    playlist.disabled=busy or not bool(folder and (Path(folder)/'playlist.m3u').is_file())
    zip_button.disabled=busy or not bool(folder and (Path(folder)/'manifest.json').is_file())
    selector.disabled=busy

def select_segment(_=None):
    try:
        n=selector.value; folder=state['folder']
        segment_text.value=(Path(folder)/'transcripts'/f'{n:06d}.txt').read_text(encoding='utf-8') if folder and n is not None else ''
    except Exception: segment_text.value=''
    segment_player.clear_output(); update_buttons()
selector.observe(select_segment,names='value')

def refresh_segments():
    folder=state['folder']
    if not folder or not (Path(folder)/'manifest.json').is_file(): return
    m=read_manifest(folder); old=selector.value
    selector.options=[(f"{s['index']:06d} · {'✓' if (Path(folder)/s['audio']).is_file() else 'chờ'} · {s['text'][:55]}",s['index']) for s in m['segments']]
    if old in [s['index'] for s in m['segments']]: selector.value=old
    folder_label.value='<small>Thư mục chương: '+html.escape(str(folder))+'</small>'
    select_segment()

def list_chapters(_=None):
    if state['busy']: return
    opts=[]
    for p in sorted((OUTPUT_DIR/'chapters').glob('*/manifest.json')):
        try: m=read_manifest(p.parent); opts.append((str(m['title'])+' · '+m['job_key'][:8],str(p.parent)))
        except Exception: continue
    chapters.options=opts


def set_form(a):
    chapter.value=a.get('chapter','chapter_001'); text.value=a['text']; enabled.value=a['enabled']; instruction.value=a['instruction']
    chunk.value=a['chunk_size']; steps.value=a['steps']; gap.value=a['gap_ms']; seed.value=a['seed']; adaptive.value=a.get('adaptive_gap',False)

def load_chapter(_=None):
    if state['busy'] or not chapters.value: return
    try:
        folder=Path(chapters.value); m=read_manifest(folder)
        if m['cache_sha256']!=INFO.get('cache_sha256') or m['model_revision']!=INFO['revision']:
            raise ValueError('Chương này dùng giọng hoặc revision khác. Nạp đúng giọng trước khi tiếp tục.')
        set_form(m['params']); state.update(folder=str(folder),path=str(folder/'chapter.wav') if (folder/'chapter.wav').is_file() else None,args=dict(m['params'],chapter_root=str(OUTPUT_DIR/'chapters'),checkpoint_root=str(CHECKPOINT_DIR)))
        refresh_segments(); status.value='Đã nạp chương. Có thể nghe từng đoạn hoặc Tạo audio để tiếp tục.'
        try:
            p=json.loads((folder/'progress.json').read_text(encoding='utf-8')); progress.value=100*p['done_chars']/max(1,p['total_chars'])
        except Exception: progress.value=0
    except Exception as e: status.value='<b>Lỗi:</b> '+html.escape(str(e))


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
            if kind=='start':
                state['folder']=ev['folder']; folder_label.value='<small>Thư mục chương: '+html.escape(ev['folder'])+'</small>'
                status.value=f"Đã chia văn bản thành {ev['total']} đoạn."
            elif kind=='segment':
                status.value=f"Đang xử lý đoạn {ev['index']}/{ev['total']} (GPU hoặc checkpoint)…"
                if cell_mode: print(status.value,flush=True)
            elif kind=='progress':
                progress.value=100*ev['done']/ev['chars']
                status.value=f"Hoàn tất {ev.get('completed',ev['index'])}/{ev['total']} đoạn · {progress.value:.1f}% · {ev['audio_seconds']:.1f} giây audio"+(' · Khôi phục checkpoint' if ev.get('reused') else '')
                if cell_mode: print(status.value,flush=True)
            elif kind=='result':
                state['path']=ev['path']; state['folder']=ev['folder']
                if ev.get('complete'):
                    progress.value=100; progress.bar_style='success'
                    status.value=f"<b>Hoàn thành</b> · {ev['segments']} đoạn · {ev['audio_seconds']:.1f} giây · {ev['sample_rate']} Hz"
                    p=Path(ev['path'])
                    if p.stat().st_size<=25*1024**2: player.append_display_data(Audio(filename=str(p),normalize=False))
                    else: log.append_stdout('Audio dài: nhấn Tải audio WAV để nghe toàn bộ.\n')
                    if cell_mode: print('Đã lưu:',p,flush=True)
                else: status.value=f"Đã lưu {ev['segments']} đoạn. Nhấn Tạo audio để hoàn thành phần còn thiếu."
                log.append_stdout('Thư mục chương: '+ev['folder']+'\n')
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
        if state['folder']:
            final=Path(state['folder'])/'chapter.wav'; state['path']=str(final) if final.is_file() else None
        try: refresh_segments(); update_buttons(); list_chapters()
        except Exception as e: log.append_stdout('Lỗi làm mới danh sách: '+str(e)+'\n')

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
        state['busy']=True; state['path']=None; state['folder']=None
    for c in controls: c.disabled=True
    update_buttons(); progress.value=0; progress.bar_style='info'; status.value='Đang gửi tác vụ…'; timer.value=''; player.clear_output(); log.clear_output()
    args=dict(chapter=chapter.value,adaptive_gap=adaptive.value,text=text.value,instruction=instruction.value if enabled.value else '',enabled=enabled.value,chunk_size=chunk.value,steps=steps.value,gap_ms=gap.value,seed=seed.value,chapter_root=str(OUTPUT_DIR/'chapters'),checkpoint_root=str(CHECKPOINT_DIR))
    state['args']=dict(args)
    try:
        atomic_json(last_job,{k:v for k,v in args.items() if k not in ('chapter_root','checkpoint_root')})
    except Exception as e:
        with state_lock: state['busy']=False
        for c in controls: c.disabled=False
        update_buttons()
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
        set_form(a)
        status.value='Đã khôi phục nội dung. Nhấn Tạo audio để tiếp tục; đoạn có checkpoint hợp lệ được tái sử dụng.'
    except Exception as e: status.value='<b>Lỗi:</b> '+html.escape(str(e))


def on_download(_):
    p=state['path']
    if p and Path(p).is_file(): files.download(p)

def segment_action(play):
    try:
        p=segment_path(state['folder'],selector.value-1)
        if read_segment(p,int(INFO['sample_rate'])) is None: raise ValueError('Đoạn chưa hoàn thành hoặc bị lỗi.')
        if play:
            segment_player.clear_output(); segment_player.append_display_data(Audio(filename=str(p),normalize=False))
        else: files.download(str(p))
    except Exception as e: status.value='<b>Lỗi:</b> '+html.escape(str(e))


def regenerate(_):
    with state_lock:
        if state['busy'] or not state['args'] or selector.value is None: return
        a=dict(state['args'],redo_index=selector.value); state['busy']=True
    for c in controls: c.disabled=True
    update_buttons(); player.clear_output(); progress.value=0; progress.bar_style='info'
    status.value='Đang tạo lại đoạn '+str(a['redo_index'])+' từ văn bản và chỉ đạo đã lưu…'
    threading.Thread(target=run_job,args=(a,),daemon=True).start()


def export_action(kind):
    with state_lock:
        if state['busy'] or not state['folder']: return
        folder=Path(state['folder']); state['busy']=True
    for c in controls: c.disabled=True
    update_buttons()
    def work():
        try:
            status.value='Đang xuất '+kind+'…'
            p=export_mp3(folder) if kind=='MP3' else export_zip(folder) if kind=='ZIP' else folder/'playlist.m3u'
            files.download(str(p)); status.value='Đã tạo: '+html.escape(str(p.name))
        except Exception as e: status.value='<b>Lỗi:</b> '+html.escape(str(e))
        finally:
            with state_lock: state['busy']=False
            for c in controls: c.disabled=False
            update_buttons()
    threading.Thread(target=work,daemon=True).start()

submit.on_click(on_submit); download.on_click(on_download); restore.on_click(restore_job)
listen_segment.on_click(lambda _:segment_action(True)); get_segment.on_click(lambda _:segment_action(False)); redo_segment.on_click(regenerate)
mp3.on_click(lambda _:export_action('MP3')); zip_button.on_click(lambda _:export_action('ZIP')); playlist.on_click(lambda _:export_action('M3U'))
refresh_chapters.on_click(list_chapters); open_chapter.on_click(load_chapter); list_chapters()
buttons_layout=W.Layout(width='100%',flex_flow='row wrap')
display(W.VBox([heading,chapter,W.HTML('<b>Văn bản cần đọc</b>'),text,count,enabled,insbox,advanced,W.HBox([submit,restore],layout=buttons_layout),W.HTML('<small>Checkpoint: '+html.escape(str(CHECKPOINT_DIR))+(' · Lưu bền vững nếu Drive đã mount' if PERSISTENT else ' · Cục bộ, mất khi runtime bị xóa')+'</small>'),progress,status,timer,folder_label,W.HBox([download,mp3,zip_button,playlist],layout=buttons_layout),player,W.HTML('<h3>Phân đoạn audio</h3>'),selector,segment_text,W.HBox([listen_segment,get_segment,redo_segment],layout=buttons_layout),segment_player,W.HTML('<small>Tạo lại chỉ đoạn đã chọn bằng văn bản và chỉ đạo đã lưu, với seed khác. Không đổi các đoạn còn lại.</small>'),W.HTML('<h3>Chương đã lưu</h3>'),chapters,W.HBox([refresh_chapters,open_chapter],layout=buttons_layout),log],layout=layout))
