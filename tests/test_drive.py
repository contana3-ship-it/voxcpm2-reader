import unittest, tempfile, sys, types, importlib.util, json, struct, zipfile
from pathlib import Path
from unittest.mock import patch

def make_model(p):
    p.mkdir(parents=True,exist_ok=True)
    for n in ('config.json','tokenizer.json','tokenizer_config.json'): (p/n).write_text('{}')
    with zipfile.ZipFile(p/'audiovae.pth','w') as z: z.writestr('data','fake')
    h=json.dumps({'x':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
    (p/'model.safetensors').write_bytes(struct.pack('<Q',len(h))+h+b'1234')

class DriveTest(unittest.TestCase):
    def test_copy_repair_reuse_and_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); rev='a'*40; src=root/'local'/rev; make_model(src)
            calls=[]
            def download(*a,**k): calls.append(k); return str(src)
            with patch.dict(sys.modules,{'huggingface_hub':types.SimpleNamespace(snapshot_download=download)}):
                spec=importlib.util.spec_from_file_location('drive_base',Path(__file__).resolve().parents[1]/'base_store.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                dest=m.resolve_base(root/'drive','main'); self.assertEqual(m.model_issues(dest),[])
                self.assertEqual(m.resolve_base(root/'drive',rev),dest); self.assertEqual(len(calls),1)
                (dest/'model.safetensors').unlink(); self.assertTrue((dest/'.complete').exists())
                self.assertEqual(m.resolve_base(root/'drive','main'),dest); self.assertEqual(calls[-1]['revision'],rev)
                (dest/'model.safetensors').write_bytes(b'version https://git-lfs.github.com/spec/v1')
                self.assertTrue(m.model_issues(dest)); m.resolve_base(root/'drive',rev)
                (dest/'model.safetensors').write_bytes((src/'model.safetensors').read_bytes()[:-1]); self.assertTrue(m.model_issues(dest)); m.resolve_base(root/'drive',rev)
                runtime=m.runtime_path(dest,True)
                try:
                    self.assertEqual(m.model_issues(runtime),[]); self.assertEqual(json.loads((runtime/'config.json').read_text())['dtype'],'float16'); self.assertEqual(json.loads((dest/'config.json').read_text()),{})
                finally: __import__('shutil').rmtree(runtime)
    def test_notebook(self):
        p=next(Path(__file__).resolve().parents[1].glob('*.ipynb')); n=json.loads(p.read_text()); self.assertEqual(len(n['cells']),1); compile(''.join(n['cells'][0]['source']),str(p),'exec')
