"""Build the Pages artifact from the maintained course metadata and native data.

The pages themselves (menu, home, course, results, lectures, videos, films) are
made by qa/site_pages.py from docs/, course/ and the week guides. This script adds
the interactive cavity data, the reviewed movies and the build records.
"""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'qa'))
import site_pages
import update_course_inventory as inventory
from build_cavity_explorer import export
from build_cavity_continuation_viewer import BUNDLE as CONTINUATION_BUNDLE, export as export_continuation

def build(out):
    out=out.resolve()
    if ROOT not in out.parents or out==ROOT/'docs':
        raise ValueError('Build must be inside this checkout and outside docs/')
    # Copy only the small, published documentation tree; never raw result archives.
    out.mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'docs',out,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','.DS_Store'))
    inv=inventory.inventory()
    (out/'course_inventory.json').write_text(json.dumps(inv,indent=2)+'\n',encoding='utf-8')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (out/'build.json').write_text(json.dumps(dict(commit=commit,version=inv['course_version'],units=len(inv['modules'])))+'\n')
    export(out/'assets/cavity')
    # Export only the reviewed movies and their receipt, never native CFD arrays.
    movie_root = ROOT/'results/cavity_startup/media'
    movie_receipt = movie_root/'movies.json'
    if movie_receipt.is_file():
        import hashlib
        movie_manifest = json.loads(movie_receipt.read_text(encoding='utf-8'))
        target = out/'cavity-startup'
        target.mkdir(parents=True, exist_ok=True)
        for entry in movie_manifest['fields'].values():
            name = entry['movie']
            if Path(name).name != name:
                raise ValueError('Movie receipt must use a plain filename')
            payload = movie_root/name
            if hashlib.sha256(payload.read_bytes()).hexdigest() != entry['movie_sha256']:
                raise ValueError('Movie hash mismatch: '+name)
            shutil.copy2(payload, target/name)
        shutil.copy2(movie_receipt, target/'movies.json')
        shutil.copy2(movie_root/'index.html', target/'index.html')
    # The longer preview has its own native-time schema and route. Never
    # replace the 0..10 assets used by the original notebook and lecture.
    if (CONTINUATION_BUNDLE/'media/preview_manifest.json').is_file():
        export_continuation(out)
    # Publish reviewed result figures, without importing notebook runtimes or
    # copying native fields/checkpoints into the browser artifact.
    settling = ROOT/'results/cavity_settling'
    if (settling/'index.html').is_file():
        import hashlib
        identities=json.loads((settling/'manifest.json').read_text())['files']
        lesson=json.loads((settling/'lesson_figures/manifest.json').read_text())['files']
        admitted=[(name, item['sha256']) for name,item in identities.items() if name.startswith('figures/')]
        admitted += [(item['file'],item['sha256']) for item in lesson]
        target=out/'cavity-settling';target.mkdir(parents=True,exist_ok=True)
        shutil.copy2(settling/'index.html',target/'index.html')
        for name,expected in admitted:
            source_file=(settling/name).resolve();destination=(target/name).resolve()
            if not source_file.is_relative_to(settling.resolve()) or not destination.is_relative_to(target.resolve()):
                raise ValueError('Cavity result figure escapes its bundle')
            if hashlib.sha256(source_file.read_bytes()).hexdigest()!=expected:
                raise ValueError('Cavity figure hash mismatch: '+name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source_file,destination)
    # Last, because the pages link to the files above. A missing number, figure,
    # lecture file or repository link stops the build.
    site=site_pages.build(out,inv)
    (out/'.nojekyll').write_text('')
    print(f'Built {len(site.made)} pages for {len(inv["modules"])} course units, {len(site.figures)} figures, all seven Ghia cases, frozen model comparisons: {out}')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'tmp/pages-site')
    build(parser.parse_args().output)
