import sys, tempfile, unittest, json, hashlib, zipfile, importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from launch_colab import select_package
from install import lfs_pointers
spec=importlib.util.spec_from_file_location('register_voice',ROOT/'tools/register_voice.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

class GithubTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(); self.root=Path(self.t.name); self.models=self.root/'models'; self.models.mkdir()
    def tearDown(self): self.t.cleanup()
    def test_select_single(self):
        p=self.models/'voice.zip'; p.touch(); self.assertEqual(select_package(self.root),p)
    def test_default_and_explicit(self):
        p=self.models/'voice.zip'; p.touch(); d=self.models/'narrator'; d.mkdir(); (d/'profile.json').touch(); (d/'voice_cache.safetensors').touch()
        self.assertEqual(select_package(self.root),d); self.assertEqual(select_package(self.root,'voice.zip'),p)
    def test_no_voice_and_ambiguous(self):
        with self.assertRaises(ValueError): select_package(self.root)
        for n in ['a.zip','b.zip']: (self.models/n).touch()
        with self.assertRaises(ValueError): select_package(self.root)
        with self.assertRaises(ValueError): select_package(self.root,'../escape.zip')
    def test_lfs(self):
        p=self.models/'voice.zip'; p.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:0')
        self.assertEqual(list(lfs_pointers(self.root)),[p]); p.write_bytes(b'PK'); self.assertEqual(list(lfs_pointers(self.root)),[])
    def test_import_cache_from_full_zip(self):
        raw=b'mock'; meta={'schema_version':1,'mode':'reference','model_id':'openbmb/VoxCPM2','voxcpm_version':'2.0.3','model_revision':'a'*40,'cache_sha256':hashlib.sha256(raw).hexdigest(),'includes_base_model':True}
        source=self.root/'orig.zip'
        with zipfile.ZipFile(source,'w') as z:
            z.writestr('profile.json',json.dumps(meta)); z.writestr('voice_cache.safetensors',raw); z.writestr('base_model/config.json','{}')
        d=mod.register(source,self.models,'narrator')
        self.assertEqual((d/'voice_cache.safetensors').read_bytes(),raw); self.assertFalse(json.loads((d/'profile.json').read_text())['includes_base_model']); self.assertFalse((d/'base_model').exists()); self.assertEqual(select_package(self.root),d)
