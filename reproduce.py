"""Run the full matrix in a new local output directory, preserving published results."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='rerun');a=p.parse_args()
    out=(ROOT/a.output).resolve()
    if out==ROOT or ROOT in out.parents and out.parts[len(ROOT.parts)] in ['data','models','results','figures','reports']:
        raise SystemExit('Choose a separate output directory such as rerun.')
    if out.exists() and any(out.iterdir()):raise SystemExit('Output must be empty; choose a new directory.')
    if not (ROOT/'models/base/model.safetensors').exists():raise SystemExit('First run: python fetch_assets.py')
    out.mkdir(parents=True,exist_ok=True)
    for folder in ['data/raw','models/base','config','data/diagnostics']:
        for src in (ROOT/folder).rglob('*'):
            if not src.is_file():continue
            dst=out/src.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(src,dst)
            except OSError:shutil.copy2(src,dst)
    env=os.environ.copy();env.update(COURSE_PROJECT_ROOT=str(out),PYTHONUTF8='1',HF_HUB_OFFLINE='1')
    steps=[['prepare_data.py'],['classical_baselines.py'],['experiment.py','all'],
           ['diagnostics.py'],['build_error_cases.py'],['data_profile.py'],['plot_results.py'],['verify_project.py']]
    for step in steps:
        print('RUN',' '.join(step),flush=True)
        subprocess.run([sys.executable,str(ROOT/step[0]),*step[1:]],cwd=ROOT,env=env,check=True)
    print('Finished. New models and results:',out)

if __name__=='__main__':main()
