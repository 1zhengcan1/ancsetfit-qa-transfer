"""Download the exact input revisions used by the submitted experiments."""
from pathlib import Path
import argparse, hashlib, json, shutil, urllib.request

ROOT=Path(__file__).resolve().parent
DESTINATIONS={'sentence-transformers/paraphrase-mpnet-base-v2':'models/base',
              'ailsntua/QEvasion':'data/raw/qevasion','nyu-mll/glue':'data/raw/glue',
              'SetFit/emotion':'data/raw/emotion'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-only',action='store_true')
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    manifest=json.loads((ROOT/'data/download_manifest.json').read_text(encoding='utf-8'))
    hashes={k.replace('\\','/'):v for k,v in json.loads((ROOT/'data/asset_sha256.json').read_text()).items()}
    checked=0
    for entry in manifest:
        if entry['kind']=='code' or (args.data_only and entry['kind']!='dataset'):continue
        prefix='datasets/' if entry['kind']=='dataset' else ''
        for name in entry['files']:
            relative=DESTINATIONS[entry['repo']]+'/'+name
            target=ROOT/relative;expected=hashes[relative]
            if not target.exists() or sha(target)!=expected:
                if args.check_only:raise RuntimeError('Missing or mismatched: '+relative)
                target.parent.mkdir(parents=True,exist_ok=True)
                url=f"https://huggingface.co/{prefix}{entry['repo']}/resolve/{entry['revision']}/{name}"
                temporary=target.with_suffix(target.suffix+'.download')
                request=urllib.request.Request(url,headers={'User-Agent':'course-reproduction/1.0'})
                with urllib.request.urlopen(request,timeout=120) as response,temporary.open('wb') as out:
                    shutil.copyfileobj(response,out,1024*1024)
                if sha(temporary)!=expected:raise RuntimeError('SHA256 mismatch: '+relative)
                temporary.replace(target)
            checked+=1;print('VERIFIED',relative,flush=True)
    print(f'{checked} immutable input files verified.')

if __name__=='__main__':main()
