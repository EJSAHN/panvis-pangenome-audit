"""Check the distributed files, then replay the tabular analyses and figures in a temporary copy."""
from pathlib import Path
import sys,subprocess,tempfile,hashlib,os,shutil,math
base=Path(__file__).resolve().parent
def check(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'): raise SystemExit('Enable assertions for all checks')
    records=[line.split('  ',1) for line in (base/'03_reproduce/SHA256SUMS.txt').read_text(encoding='utf8').splitlines()]
    for h,f in records:
        if check(base/f)!=h:raise ValueError(f)
    print('Hashes verified:',len(records),flush=True)
    if '--hash-only' in sys.argv:return
    import openpyxl
    import fitz
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        for _,name in records:
            file=root/name;file.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(base/name,file)
        for code in ('04','03b','04b','05','04'):
            file,=(root/'03_reproduce').glob(code+'_*.py')
            subprocess.run([sys.executable,'-B',str(file)],check=True,cwd=root,env=dict(os.environ,MPLBACKEND='Agg',PYTHONUTF8='1'))
        n=0
        for _,s in records:
            a=base/s;b=root/s
            if check(a)==check(b):continue
            if b.suffix=='.xlsx':
                u,v=[openpyxl.load_workbook(f,read_only=True) for f in (a,b)]
                if u.sheetnames!=v.sheetnames:raise ValueError(s)
                for w,t in zip(u,v,strict=True):
                    for x,y in zip(w.values,t.values,strict=True):
                        for l,r in zip(x,y,strict=True):
                            if l==r or (type(l) in (int,float) and type(r) in (int,float) and math.isclose(l,r,rel_tol=2e-14,abs_tol=1e-16)):continue
                            raise ValueError(s+' '+t.title)
                u.close();v.close()
            elif b.suffix=='.pdf':
                with fitz.open(a) as u,fitz.open(b) as v:
                    for x,y in zip(u,v,strict=True):
                        if x.get_text()!=y.get_text() or x.get_pixmap(dpi=180).samples!=y.get_pixmap(dpi=180).samples:raise ValueError(s+' rendered figure differs')
            elif b.suffix in ('.csv','.tsv','.json','.txt','.md') and a.read_text(encoding='utf-8-sig')==b.read_text(encoding='utf-8-sig'):pass
            else:raise ValueError(s+' differs')
            n+=1
        print('Replay verified. Files compared after normalization:',n)
if __name__=='__main__':main()
