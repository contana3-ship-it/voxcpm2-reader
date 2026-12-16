import unittest,tempfile,zipfile,json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bundle import prepare,discover
from reader_utils import split_text,make_target

class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.data=b'fake-cache-for-bundle-test'; self.m={'schema_version':1,'mode':'reference','model_id':'openbmb/VoxCPM2','voxcpm_version':'2.0.3','model_revision':'a'*40,'cache_sha256':hashlib.sha256(self.data).hexdigest()}
    def tearDown(self): self.tmp.cleanup()
    def pkg(self,extra=None,meta=None,data=None):
        p=self.root/'voice.zip'
        with zipfile.ZipFile(p,'w') as z:
            z.writestr('profile.json',json.dumps(meta or self.m)); z.writestr('voice_cache.safetensors',self.data if data is None else data)
            for n,v in (extra or {}).items(): z.writestr(n,v)
        return p
    def test_zip(self):
        p=self.pkg(); dest=self.root/'out'; self.assertEqual(prepare(p,dest),self.m); self.assertEqual((dest/'voice_cache.safetensors').read_bytes(),self.data)
    def test_full(self):
        p=self.pkg({'base_model/config.json':'{}','base_model/weights.bin':'test'},dict(self.m,includes_base_model=True)); dest=self.root/'out'; prepare(p,dest); self.assertTrue((dest/'base_model/weights.bin').exists())
    def test_bad_checksum(self):
        with self.assertRaises(ValueError): prepare(self.pkg(data=b'bad'),self.root/'out')
        self.assertFalse((self.root/'out').exists())
    def test_traversal(self):
        with self.assertRaises(ValueError): prepare(self.pkg({'base_model/../../escape':'x'}),self.root/'out')
        self.assertFalse((self.root/'escape').exists())
    def test_directory(self):
        d=self.root/'model'; d.mkdir(); (d/'profile.json').write_text(json.dumps(self.m)); (d/'voice_cache.safetensors').write_bytes(self.data); self.assertIn(d,discover(self.root)); prepare(d,self.root/'out')
    def test_split(self):
        text=('Sa Tăng chợt dừng bước. Trên bờ Vong Hà, màn sương dần tan. '*50)+'\nMột người xuất hiện.'
        parts=split_text(text,120); self.assertTrue(all(0<len(x)<=120 for x in parts)); self.assertEqual(' '.join(parts),' '.join(text.split()))
    def test_instruction(self):
        self.assertEqual(make_target('Xin chào','ignored',False),'Xin chào'); self.assertEqual(make_target('Xin chào','Warm',True),'(Warm)Xin chào')
        with self.assertRaises(ValueError): make_target('Xin chào','',True)
    def test_huge_word(self): self.assertEqual(''.join(split_text('a'*200,80)),'a'*200)
if __name__=='__main__': unittest.main()

class LongReaderTest(unittest.TestCase):
    def test_over_100k(self):
        text='Sa Tăng nhìn Vong Hà. '*6000
        self.assertGreater(len(text),100000)
        parts=split_text(text)
        self.assertEqual(' '.join(parts),' '.join(text.split()))
        self.assertTrue(all(0<len(p)<=240 for p in parts))
