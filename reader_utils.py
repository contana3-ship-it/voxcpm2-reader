import re

def split_text(text,limit=240):
    """Prefer sentence/paragraph boundaries; preserve all non-whitespace characters."""
    if not 80<=limit<=600: raise ValueError('Độ dài đoạn: 80–600 ký tự.')
    text=re.sub(r'\r\n?', '\n', text).strip()
    if not text: raise ValueError('Chưa nhập văn bản.')
    chunks=[]
    for paragraph in re.split(r'\n\s*\n|\n',text):
        remaining=' '.join(paragraph.split())
        if not remaining: continue
        while len(remaining)>limit:
            head=remaining[:limit+1]
            # Sentence ending, then clause ending, then whitespace.
            candidates=[m.end() for m in re.finditer(r'[.!?…][”’\"\']?(?=\s|$)',head) if m.end()<=limit and m.end()>=limit//3]
            if not candidates: candidates=[m.end() for m in re.finditer(r'[,;:](?=\s|$)',head) if m.end()<=limit and m.end()>=limit//3]
            cut=candidates[-1] if candidates else head.rfind(' ',0,limit+1)
            if cut<=0: cut=limit
            chunks.append(remaining[:cut].strip()); remaining=remaining[cut:].lstrip()
        if remaining: chunks.append(remaining)
    return chunks

def make_target(text,instruction,enabled):
    if not enabled: return text
    ins=' '.join(re.sub(r'[()（）]',' ',instruction).split())
    if not ins: raise ValueError('Đã bật điều phối nhưng chưa nhập chỉ đạo.')
    if len(ins)>500: raise ValueError('Chỉ đạo tối đa 500 ký tự.')
    return f'({ins}){text}'
