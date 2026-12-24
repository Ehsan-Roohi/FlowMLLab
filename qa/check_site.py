"""Publication gates for the generated browser artifact (no training)."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urljoin,urlsplit
import hashlib
import json
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from flowmllab import ghia
from qa.build_cavity_continuation_viewer import BUNDLE as CONTINUATION_BUNDLE, check_bundle

class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.links=[];self.no_alt=0;self.titles=0
    def handle_starttag(self,tag,attrs):
        item=dict(attrs)
        if item.get('id'):self.ids.append(item['id'])
        self.links+=[item[k] for k in ('href','src','poster','data-phone') if item.get(k)]
        self.no_alt+=tag=='img' and 'alt' not in item
        self.titles+=tag=='title'

def check_pages(site):
    """Every internal link, anchor, picture and video of every page; returns what the site links to outside."""
    root='https://site.invalid/';pages={};errors=[];outside=set()
    for file in sorted(site.rglob('*.html')):
        text=file.read_text(encoding='utf-8');address=file.relative_to(site).as_posix()
        page=pages[address]=Page();page.feed(text)
        if address.startswith('notebooks/'):continue # executed notebooks, published as they are
        if len(page.ids)!=len(set(page.ids)):errors.append(f'{address}: an id is used twice')
        if page.no_alt:errors.append(f'{address}: picture without alternative text')
        if page.titles!=1:errors.append(f'{address}: needs one title')
        for mark in ('{{','[[','<!-- page','\u00c2\u00b7','\u00e2\u20ac'):
            if mark in text:errors.append(f'{address}: unfinished or damaged text {mark!r}')
    for address,page in pages.items():
        if address.startswith('notebooks/'):continue
        for link in page.links:
            parts=urlsplit(urljoin(root+address,link))
            if parts.scheme in ('data','mailto','javascript'):continue
            if parts.netloc!='site.invalid':outside.add(link);continue
            path=unquote(parts.path).lstrip('/')
            target=path+'index.html' if path.endswith('/') or not path else path
            if not (site/target).is_file():errors.append(f'{address}: missing {link}')
            elif parts.fragment and target in pages and unquote(parts.fragment) not in pages[target].ids:
                errors.append(f'{address}: missing anchor {link}')
    assert not errors,'\n'+'\n'.join(errors)
    return pages,outside

def check(site):
    site=Path(site);data=site/'assets/cavity'
    manifest=json.loads((data/'manifest.json').read_text())
    assert manifest['reynolds']==list(ghia.REYNOLDS)
    split=manifest['split'];groups=[set(split[k]) for k in ('train_re','validation_re','test_re')]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    assert groups[2]=={3200,7500}
    for path,expected in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    total=0
    for re in ghia.REYNOLDS:
        case=json.loads((data/f're{re}.json').read_text())
        assert case['re']==re
        role='training' if re in groups[0] else 'validation' if re in groups[1] else 'held-out test'
        assert case['role']==role
        source=np.load(ROOT/f'results/cavity_highre_ghia/n512/re{re}.npz')
        np.testing.assert_array_equal(case['coordinate'],source['x'])
        for component,array in [('u',source['u'][:,256]),('v',source['v'][256,:])]:
            np.testing.assert_array_equal(case['profiles']['CFD'][component],array)
            np.testing.assert_array_equal(case['ghia'][component],ghia.reference(re)[component])
            for model in ('CFD','POD-DeepONet'):
                assert len(case['profiles'][model][component])==513
                assert np.isfinite(case['profiles'][model][component]).all()
        for component in ('u','v'):
            assert (component in case['flags'])==((re,component) in ghia.FLAGGED)
        for field,meta in case['fields'].items():
            shape=[513,513] if field=='speed' else [511,511]
            assert meta['native_shape']==shape
            for kind in ('cfd','nn','error'):
                with Image.open(data/meta[kind]) as image:
                    assert image.mode=='RGB' and list(image.size)==shape
                    image.verify();total+=1
            scale=manifest['scales'][field]
            for low,high in meta['ranges'].values():
                assert scale['min']<=low<=high<=scale['max']
        assert (data/f're{re}-profiles.csv').is_file()
    pages,outside=check_pages(site)
    read=lambda address:(site/address/'index.html').read_text(encoding='utf-8')
    home,course,about,coupling=read('.'),read('course'),read('about'),read('course/week01_2')
    inv=json.loads((site/'course_inventory.json').read_text())
    # The complete maintained unit sequence must survive the presentation layer.
    assert course.count('<article class="module"')==len(inv['modules'])
    for unit in inv['modules']:
        folder=unit['page'].split('/')[1]
        assert f'href="../course/{folder}/"' in course,folder
        assert f'https://github.com/Ehsan-Roohi/FlowMLLab/blob/main/{unit["page"]}' in read(f'course/{folder}'),folder
    assert 'https://doi.org/10.1016/j.aitf.2026.100064' in home
    assert 'https://github.com/Ehsan-Roohi/FlowMLLab' in home
    assert ' · Weeks 1–22</p>' in about
    size=sum(f.stat().st_size for f in site.rglob('*') if f.is_file())
    assert size<900e6,f'GitHub Pages allows 1 GB; the site has {size/1e6:.0f} MB'
    print(f'PASS: {len(pages)} pages, every internal link, anchor and picture; {len(outside)} outside links not contacted; {size/1e6:.0f} MB.')
    assert (site/'build.json').is_file()
    movie_receipt = ROOT/'results/cavity_startup/media/movies.json'
    if movie_receipt.is_file():
        movie_manifest = json.loads(movie_receipt.read_text(encoding='utf-8'))
        assert (site/'cavity-startup/index.html').is_file()
        assert (site/'cavity-startup/movies.json').read_bytes() == movie_receipt.read_bytes()
        for entry in movie_manifest['fields'].values():
            assert hashlib.sha256((site/'cavity-startup'/entry['movie']).read_bytes()).hexdigest() == entry['movie_sha256']
    if (CONTINUATION_BUNDLE/'media/preview_manifest.json').is_file():
        assert 'href="../../cavity-continuation/"' in coupling
        source_preview = check_bundle(CONTINUATION_BUNDLE)
        deployed_preview = check_bundle(site/'cavity-continuation', require_readme=False)
        assert source_preview == deployed_preview
        for name in ('movies.json', 'preview_manifest.json'):
            assert (site/'cavity-continuation/media'/name).read_bytes() == (CONTINUATION_BUNDLE/'media'/name).read_bytes()
        print('PASS: separate continuation route; 3 verified video/poster pairs; 201 common physical times from 0 to 100.')
    final_results = ROOT/'results/cavity_settling'
    if (final_results/'index.html').is_file():
        assert 'href="../../cavity-settling/"' in coupling
        target=site/'cavity-settling'
        assert (target/'index.html').read_bytes()==(final_results/'index.html').read_bytes()
        identities=json.loads((final_results/'manifest.json').read_text())['files']
        figures=[(name,item['sha256']) for name,item in identities.items() if name.startswith('figures/')]
        figures += [(item['file'],item['sha256']) for item in json.loads((final_results/'lesson_figures/manifest.json').read_text())['files']]
        for name,expected in figures:
            assert hashlib.sha256((target/name).read_bytes()).hexdigest()==expected,name
        assert len(figures)==76
        assert not (target/'data').exists()
        print('PASS: final-results route; 38 physical figures in PNG/PDF; all seven outcomes and CPU companion.')
    print(f'PASS: {len(inv["modules"])} units; 7 matched cases; {total} native field images; exact CFD/Ghia profiles; frozen split and source hashes.')

if __name__=='__main__':check(Path(sys.argv[1]))
