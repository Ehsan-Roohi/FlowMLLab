"""Pages of the FlowMLLab website.  qa/build_site.py calls build() after it has copied docs/.

Three kinds of pages are made here:

* page sources: every docs/**/index.html that starts with  <!-- page {...json...} -->
  is only the text of a page.  It gets the common head, menu and foot of docs/_frame.html.
* one page for every unit of the course, made from weeks/<unit>/README.md, course/catalog.json
  and the lectures folder: course/<unit>/index.html.
* blocks inside the page sources ({{block NAME}}): the list of units, the list of lectures.

Page sources can use

  gh:PATH        a link to a file or folder of this repository on GitHub (checked: it must exist)
  colab:PATH     a link that opens a notebook in Colab
  pub:PATH       a link to a copy of a repository file that is published with the site
  fig:PATH       a web copy of a picture of this repository (only in <img src="...">)
  {{FILE | KEY | FORMAT}}   a number, read from a JSON or CSV file of this repository
  {{FILE | "text"}}         a text that must stand in this file, exactly as written; with
                            "... <<part>> ..." the whole text is checked and the part is shown,
                            and with | FORMAT behind it a number is shown with fewer digits

so that no number is typed by hand: if a result file changes, the page changes with it, and if a
number or a file is gone, the build stops with a message.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import csv
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE_URL = 'https://ehsan-roohi.github.io/FlowMLLab/'
GH_BLOB = 'https://github.com/Ehsan-Roohi/FlowMLLab/blob/main/'
GH_TREE = 'https://github.com/Ehsan-Roohi/FlowMLLab/tree/main/'
COLAB = 'https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/'
PAGE = re.compile(r'^\s*<!-- page (\{.*?\}) -->\s*', re.S)
FIGURE_WIDTH = 1800
CARD_WIDTH = 900  # pixels of a part of a picture on a card

class SiteError(ValueError):
    pass


# ------------------------------------------------------------------ repository

@lru_cache(maxsize=1)
def tracked() -> frozenset:
    """All files and folders of the repository, also those left out of a sparse checkout."""
    names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    names = {n for n in names if n}
    folders = set()
    for n in names:
        while '/' in n:
            n = n.rsplit('/', 1)[0]
            folders.add(n)
    return frozenset(names | folders)


def need(path: str) -> str:
    path = path.strip().rstrip('/')
    if path not in tracked() and not (ROOT / path).exists():
        raise SiteError(f'not in the repository: {path}')
    return path


def github(path: str) -> str:
    path, _, fragment = path.partition('#')
    path = need(path)
    folder = not posixpath.splitext(path)[1] and any(t.startswith(path + '/') for t in tracked())
    return (GH_TREE if folder else GH_BLOB) + quote(path) + ('#' + fragment if fragment else '')


def size_text(path: str) -> str:
    n = (ROOT / path).stat().st_size
    return f'{n / 1e6:.1f} MB' if n >= 95_000 else f'{max(1, round(n / 1e3))} kB'


# ------------------------------------------------------------------ numbers

@lru_cache(maxsize=None)
def _json(path: str):
    return json.loads((ROOT / need(path)).read_text(encoding='utf-8'))


@lru_cache(maxsize=None)
def _csv(path: str):
    with (ROOT / need(path)).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def _text(path: str) -> str:
    return (ROOT / need(path)).read_text(encoding='utf-8')


def _same(value, wanted: str) -> bool:
    if str(value) == wanted:
        return True
    try:
        return float(value) == float(wanted)
    except (TypeError, ValueError):
        return False


def _pick(rows, condition: str, where: str):
    wanted = [c.split('=', 1) for c in condition.split(',')]
    found = [r for r in rows if all(_same(r.get(k.strip()), v.strip()) for k, v in wanted)]
    if len(found) != 1:
        raise SiteError(f'{where}: {len(found)} rows for [{condition}]')
    return found[0]


def lookup(path: str, key: str):
    """json: a.b[2].c or rows[model=x,step=5].error ; csv: [col=value,...].column
    mean[col=value,...].column (csv) or mean rows[a=x,...].b.c (json): the mean over all matching rows"""
    value = _csv(path) if path.endswith('.csv') else _json(path)
    m = re.fullmatch(r'\s*mean\s*(\w*)\[([^\]]*)\]\.([\w.]+)\s*', key)
    if m:
        wanted = [c.split('=', 1) for c in m[2].split(',')]
        found = []
        for row in value[m[1]] if m[1] else value:
            if all(_same(row.get(k.strip()), v.strip()) for k, v in wanted):
                for part in m[3].split('.'):
                    row = row[part]
                found.append(float(row))
        if not found:
            raise SiteError(f'{path}: no rows for {key!r}')
        return sum(found) / len(found)
    for part in re.findall(r'[^.\[\]]+|\[[^\]]*\]', key.strip()):
        try:
            if part.startswith('['):
                inner = part[1:-1]
                value = _pick(value, inner, path) if '=' in inner else value[int(inner)]
            else:
                value = value[part.replace('~', '.')]
        except (KeyError, IndexError, TypeError) as error:
            raise SiteError(f'{path}: no {key!r} ({error!r})') from None
    return value


def show(value, form: str) -> str:
    """pct2: fraction as percent, 2 decimals; p2: a percent already; f3: decimals; int: 12,345"""
    form = form.strip()
    if form in ('', 'str'):
        return html.escape(str(value))
    x = float(value)
    if form.startswith('abs '):
        return show(abs(x), form[4:])
    m = re.fullmatch(r'(pct|p|f|e|s)(\d)', form)
    if form == 'int':
        text = f'{x:,.0f}'
    elif not m:
        raise SiteError(f'unknown number format {form!r}')
    elif m[1] == 'pct':
        text = f'{100 * x:.{m[2]}f}%'
    elif m[1] == 'p':
        text = f'{x:.{m[2]}f}%'
    elif m[1] == 'f':
        text = f'{x:.{m[2]}f}'
    elif m[1] == 's':
        text = f'{x:+.{m[2]}f}'
    else:
        mantissa, power = f'{x:.{m[2]}e}'.split('e')
        text = f'{mantissa}&nbsp;×&nbsp;10<sup>{int(power)}</sup>'
    return text.replace('-', '−')


def number(expression: str) -> str:
    m = re.fullmatch(r'\s*(\S+)\s*\|\s*"(.*)"\s*(?:\|\s*(\w+)\s*)?', expression, re.S)
    if m:
        path, words = m[1], m[2]
        plain = words.replace('<<', '').replace('>>', '')
        if ' '.join(plain.split()) not in ' '.join(_text(path).split()):
            raise SiteError(f'{path} does not contain {plain!r}')
        part = re.search(r'<<(.*?)>>', words, re.S)
        if m[3]:  # the same number with fewer digits
            return show(float((part[1] if part else words).strip(' %*')), m[3])
        text = html.escape(part[1] if part else words, quote=False)
        return re.sub(r'(?<=\d)\s+%', '%', text)
    parts = [p.strip() for p in expression.split('|')]
    if len(parts) != 3:
        raise SiteError(f'cannot read {{{{{expression}}}}}')
    return show(lookup(parts[0], parts[1]), parts[2])


# ------------------------------------------------------------------ lectures

def lecture_table() -> list:
    """week, title, path and topics of every PDF in the tables of lectures/README.md"""
    rows = []
    for line in _text('lectures/README.md').splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split(' | ')]
        links = re.findall(r'\[([^\]]+)\]\((week[^)]+\.pdf)\)', line)
        if not line.startswith('|') or not links:
            continue
        topics = cells[2] if len(cells) > 3 else ''
        for i, (title, name) in enumerate(links):
            rows.append(dict(week=cells[0], title=title, path='lectures/' + name, topics='' if i else topics))
    return rows


# ------------------------------------------------------------------ published files

class Site:
    """The folder that is being built, and what has been put in it."""

    def __init__(self, out: Path, inventory: dict):
        self.out = out
        self.inventory = inventory
        self.pages = {p['path']: p['pages'] for p in inventory['lecture_pdfs']}
        self.units = inventory['modules']
        self.site = json.loads((ROOT / 'course/site.json').read_text(encoding='utf-8'))
        self.lectures = lecture_table()
        self.published: dict[str, str] = {}
        self.figures: dict[str, tuple] = {}
        self.made: list[str] = []
        known = {u for p in self.site['parts'] for u in p['units']}
        rest = [u['id'] for u in self.units if u['id'] not in known]
        if rest:  # a new unit is shown at once, also before somebody has sorted it
            self.site['parts'].append(dict(id='more', weeks='New', title='More units', units=rest))

    # a copy at the same place as in the repository: lectures/x.pdf -> <site>/lectures/x.pdf
    def publish(self, path: str) -> str:
        path = need(path)
        source = ROOT / path
        if not source.is_file():
            raise SiteError(f'to publish {path} the file must be checked out')
        if path.startswith('docs/'):
            return path[5:]
        if path not in self.published:
            target = self.out / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            self.published[path] = path
        return path

    # a web copy of a picture: at most FIGURE_WIDTH wide, webp; "path@left,top,right,bottom" is a part of it
    def figure(self, name: str) -> tuple:
        if name in self.figures:
            return self.figures[name]
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        path, _, part = name.partition('@')
        source = ROOT / need(path)
        if not source.is_file():
            raise SiteError(f'to show {path} the file must be checked out')
        target = self.out / 'assets/fig' / re.sub(r'^docs/assets/', '', path)
        if source.suffix.lower() in ('.svg', '.gif') and not part:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            size = (None, None)
            if source.suffix.lower() == '.gif':
                with Image.open(source) as im:
                    size = im.size
        else:
            width = CARD_WIDTH if part else FIGURE_WIDTH
            target = target.with_name(target.stem + ('-' + re.sub(r'[^\d,]', '', part).replace(',', '-') if part else '') + '.webp')
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source) as im:
                im = im.convert('RGBA')
                if part:
                    x0, y0, x1, y1 = (float(v) for v in part.split(','))
                    im = im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height)))
                paper = Image.new('RGBA', im.size, 'white')
                paper.alpha_composite(im)
                im = paper.convert('RGB')
                if im.width > width:
                    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
                size = im.size
                im.save(target, 'WEBP', quality=90, method=4)
        self.figures[name] = (target.relative_to(self.out).as_posix(), *size)
        return self.figures[name]

    # -------------------------------------------------------------- one page
    def write(self, address: str, meta: dict, body: str) -> None:
        """address: '' for the home page, 'results/wakes/' for the others"""
        root = '../' * address.count('/')
        page = (ROOT / 'docs/_frame.html').read_text(encoding='utf-8')
        page = re.sub(r'<!--\s*frame:.*?-->\s*', '', page, flags=re.S)
        menu = meta.get('menu', '')
        page = page.replace(f'data-menu="{menu}"', 'aria-current="page"') if menu else page
        for parent in meta.get('under', '').split():
            page = page.replace(f'class="dd" data-dd="{parent}"', 'class="dd cur"')
        page = re.sub(r' data-(?:menu|dd)="[^"]*"', '', page)
        title = meta['title']
        values = {
            'title': html.escape(title if address == '' else f'{title} | FlowMLLab', quote=False),
            'og_title': html.escape(title),
            'description': html.escape(meta['description']),
            'url': SITE_URL + address,
            'image': SITE_URL + meta.get('image', 'assets/social.jpg'),
            'head': meta.get('head', ''),
            'root': root or './',
            'body': body,
            'year': '2026',
        }
        page = re.sub(r'\[\[(\w+)\]\]', lambda m: values[m[1]], page)
        page = self.fill(page, root, address)
        target = self.out / address / 'index.html'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding='utf-8', newline='\n')
        self.made.append(address)

    def fill(self, text: str, root: str, address: str) -> str:
        where = address or 'home'
        problems = []

        def attempt(function):
            def inner(match):
                try:
                    return function(match)
                except SiteError as error:
                    problems.append(f'{where}: {error}')
                    return match[0]
            return inner

        def placeholder(m):
            words = m[1].strip()
            if words.startswith('block '):
                return self.fill(self.block(words[6:].strip()), root, address)
            if words.startswith('size '):
                return size_text(need(words[5:]))
            if words.startswith('pages '):
                return str(self.page_count(need(words[6:].strip())))
            if words.startswith('count '):
                return f'{self.inventory["counts"][words[6:].strip()]:,}'
            if words == 'version':
                return html.escape(self.inventory['course_version'])
            if words == 'units':
                return str(len(self.units))
            return number(words)

        text = re.sub(r'\{\{(.+?)\}\}', attempt(placeholder), text, flags=re.S)

        def picture(m):
            before, path, after = m[1], m[2], m[3]
            name, w, h = self.figure(html.unescape(path))
            size = f' width="{w}" height="{h}"' if w and 'width=' not in before + after else ''
            lazy = '' if 'loading=' in before + after else ' loading="lazy"'
            return f'<img{before} src="{root}{quote(name)}"{size}{lazy}{after}>'

        text = re.sub(r'<img((?:\s[^>]*?)?)\s+src="fig:([^"]+)"([^>]*)>', attempt(picture), text)

        def attribute(m):
            name, scheme, path = m[1], m[2], html.unescape(m[3])
            if scheme == 'gh':
                url = github(path)
            elif scheme == 'colab':
                url = COLAB + quote(need(path))
            elif scheme == 'pub':
                url = root + quote(self.publish(path))
            elif scheme == 'fig':
                url = root + quote(self.figure(path)[0])
            else:
                url = (root or './') + path
            return f'{name}="{html.escape(url)}"'

        text = re.sub(r'\b(href|src|poster|data-src|data-phone)="(gh|colab|pub|fig|site):([^"]*)"', attempt(attribute), text)
        # links to other websites open in a new tab
        text = re.sub(r'<a((?:\s[^>]*?)?)\shref="(https?://[^"]+)"(?![^>]*\btarget=)', r'<a\1 href="\2" target="_blank" rel="noopener"', text)
        if problems:
            raise SiteError('\n'.join(problems))
        return text

    # -------------------------------------------------------------- blocks
    def block(self, name: str) -> str:
        function = getattr(self, 'block_' + name.replace('-', '_').split()[0], None)
        if not function:
            raise SiteError(f'no block {name!r}')
        return function(*name.split()[1:])

    def unit(self, unit_id: str) -> dict:
        return next(u for u in self.units if u['id'] == unit_id)

    def unit_address(self, unit: dict) -> str:
        return 'course/' + unit['page'].split('/')[1] + '/'

    def readme(self, unit: dict) -> 'Readme':
        return Readme(self, unit)

    def films_of(self, unit: dict) -> list:
        return [f for f in self.site['films'] if unit['id'] in f.get('units', [])]

    def page_count(self, path: str):
        """pages of a PDF: from the inventory, and for slides from the file itself"""
        if path not in self.pages and path.endswith('.pdf'):
            from update_course_inventory import pdf_pages
            self.pages[path] = pdf_pages(ROOT / path)
        return self.pages.get(path)

    def file_note(self, path: str) -> str:
        pages = self.page_count(path)
        kind = {'.pdf': 'PDF', '.pptx': 'PowerPoint', '.mp4': 'video'}.get(posixpath.splitext(path)[1], '')
        return ', '.join(x for x in (kind, f'{pages} pages' if pages else '', size_text(path)) if x)

    def block_units(self) -> str:
        text = []
        for part in self.site['parts']:
            text.append(f'<section class="part" id="{part["id"]}" aria-labelledby="{part["id"]}-h"><p class="eyebrow">{part["weeks"]}</p><h2 id="{part["id"]}-h">{html.escape(part["title"])}</h2>\n<div class="units">')
            text += [self.unit_card(self.unit(u)) for u in part['units']]
            text.append('</div></section>')
        return '\n'.join(text)

    def unit_card(self, unit: dict) -> str:
        address = 'site:' + self.unit_address(unit)
        readme = self.readme(unit)
        words = ' '.join([unit['id'], unit['title'], unit['mode'], unit['prerequisites'], unit.get('keywords', ''), readme.intro]).lower()
        links = [f'<a href="pub:{path}">{html.escape(name)}</a>' for name, path in readme.lecture_names()]
        if len(readme.notebooks) == 1:
            links.append(f'<a href="{readme.notebook_link()}">Notebook</a>')
        elif readme.notebooks:
            links.append(f'<a href="{address}#lecture-and-notebooks">{len(readme.notebooks)} notebooks</a>')
        if readme.result:
            links.append(f'<a href="site:{readme.result}">Results</a>')
        links += [f'<a href="site:films/{f["slug"]}/">Film</a>' for f in self.films_of(unit)]
        more = ''.join(f'<p><a href="gh:{x["page"]}">{html.escape(x["title"])}</a></p>' for x in unit.get('followups', []) if not x['page'].startswith('lectures/'))
        picture = f'<a class="pic" href="{address}" tabindex="-1" aria-hidden="true"><img src="fig:{readme.image}{readme.crop}" alt="Week {unit["id"]}: {html.escape(unit["title"])}"></a>\n' if readme.image else ''
        return f'''<article class="module" data-search="{html.escape(words)}">
{picture}<div class="b"><h3><span class="eyebrow">Week {unit['id']}</span><a href="{address}">{html.escape(unit['title'])}</a></h3>
<p>{html.escape(readme.intro)}</p>
<div class="l"><a href="{address}">Open the week</a>{''.join(links)}</div>
<details><summary>Before you start</summary><p><strong>You need:</strong> {html.escape(unit['prerequisites'])}</p><p><strong>Runs as:</strong> {html.escape(unit['mode'])}</p><p><strong>Computing time (planning estimate, not measured for this version):</strong> {html.escape(unit['compute_estimate'])}</p><p>{html.escape(unit['execution_status'])} <a href="gh:{unit['setup']}">Setup guide</a></p>{more}</details></div></article>'''

    def block_lectures(self) -> str:
        """Every lecture PDF, in the order of lectures/README.md, so that both lists stay the same."""
        units = {u['id']: u for u in self.units}
        listed = {row['path'] for row in self.lectures}
        rows = self.lectures + [dict(week='', path=p, title=posixpath.basename(p)[:-4].replace('_', ' '), topics='') for p in self.pages if p.startswith('lectures/week') and p not in listed]
        out = []
        for row in rows:
            m = re.match(r'[\d.]+', row['week'])
            unit = units.get(m[0]) if m else None
            address = f'site:{self.unit_address(unit)}' if unit else 'site:course/'
            topics = re.sub(r'</?a\b[^>]*>', '', Markdown(lambda url, image=False: url).inline(row['topics']))
            out.append(f'<li><span class="w"><a href="{address}">Week {html.escape(row["week"])}</a></span><span class="t"><a href="pub:{row["path"]}">{html.escape(row["title"])}</a><span class="d">{topics}</span></span><span class="s"><a href="pub:{row["path"]}" aria-label="PDF: {html.escape(row["title"])}">PDF</a><br>{self.page_count(row["path"])} pages<br>{size_text(row["path"])}</span></li>')
        return '<ul class="lectures">\n' + '\n'.join(out) + '\n</ul>'

    def block_weeks(self, *ids) -> str:
        """links to the weeks that belong to a result page"""
        links = [f'<li><a href="site:{self.unit_address(u)}"><span>Week {u["id"]}</span> {html.escape(u["title"])}</a></li>' for u in (self.unit(i) for i in ids)]
        return '<ul class="weeks">' + ''.join(links) + '</ul>'

    def block_summary(self) -> str:
        c = self.inventory['counts']
        return (f'<p class="release">Current course version v{html.escape(self.inventory["course_version"])} · Weeks 1–22</p>\n'
                f'<p>{c["student_notebooks"]} student notebooks, including {c["historical_student_companions"]} historical companion · '
                f'{c["active_lecture_pdfs"]} active lecture PDFs · {c["lecture_pages"]} pages. Optional supplements are separate.</p>')

    def film_feature(self, film: dict) -> str:
        """One film, large: text on the left, picture on the right."""
        address = f'site:films/{film["slug"]}/'
        return (f'<section class="film" aria-label="Film"><div><p class="episode">Film {film["number"]} · {film["length"]}</p><h2><a href="{address}">{html.escape(film["title"])}</a></h2>'
                f'<p class="lead">{html.escape(film["card"])}</p><p class="btns"><a class="btn pri" href="{address}">Watch the film</a></p></div>'
                f'<a href="{address}" tabindex="-1"><img src="{address}{film["slug"]}.jpg" width="1600" height="900" alt="{html.escape(film["alt"])}"></a></section>')

    def film_line(self, film: dict) -> str:
        """One film, small: for the week pages and the result pages."""
        address = f'site:films/{film["slug"]}/'
        return (f'<a class="filmline" href="{address}"><img src="{address}{film["slug"]}.jpg" width="1600" height="900" loading="lazy" alt="">'
                f'<span><span class="eyebrow">Film · {film["length"]}</span><strong>{html.escape(film["title"])}</strong>{html.escape(film["card"])}</span></a>')

    def block_film(self, slug: str) -> str:
        film = next((f for f in self.site['films'] if f['slug'] == slug), None)
        if film is None:
            raise SiteError(f'no film {slug!r} in course/site.json')
        return self.film_line(film)

    def block_newest_film(self) -> str:
        return self.film_feature(self.site['films'][-1]) if self.site['films'] else ''

    def block_films(self) -> str:
        """The newest film large, the others side by side."""
        *others, newest = self.site['films'] or [None]
        if newest is None:
            return ''
        cards = []
        for f in reversed(others):
            cards.append(f'<a class="card" href="site:films/{f["slug"]}/"><img src="site:films/{f["slug"]}/{f["slug"]}.jpg" width="1600" height="900" loading="lazy" alt=""><span class="episode">Film {f["number"]} · {f["length"]}</span><strong>{html.escape(f["title"])}</strong><span>{html.escape(f["card"])}</span></a>')
        more = '<section class="films" aria-labelledby="more-films"><h2 id="more-films">More films</h2><div class="cards">\n' + '\n'.join(cards) + '\n</div></section>' if cards else ''
        return self.film_feature(newest) + more

    # -------------------------------------------------------------- all pages
    def sources(self):
        for path in sorted((ROOT / 'docs').rglob('index.html')):
            text = path.read_text(encoding='utf-8')
            m = PAGE.match(text)
            if m:
                address = path.parent.relative_to(ROOT / 'docs').as_posix()
                yield ('' if address == '.' else address + '/'), json.loads(m[1]), text[m.end():]

    def build(self) -> None:
        for address, meta, body in self.sources():
            self.write(address, meta, body)
        for i, unit in enumerate(self.units):
            before = self.units[i - 1] if i else None
            after = self.units[i + 1] if i + 1 < len(self.units) else None
            meta, body = unit_page(self, unit, before, after)
            self.write(self.unit_address(unit), meta, body)
        (self.out / '_frame.html').unlink(missing_ok=True)


# ------------------------------------------------------------------ README -> page

class Markdown:
    """The part of Markdown that the week pages use, with a function that translates the links."""

    TAG = re.compile(r'</?(?:br|i|em|b|strong|sub|sup|a|p|img|details|summary|div|span|code)\b[^>]*>|<!--.*?-->', re.S)
    URL = r'\(((?:[^()\s]|\([^()\s]*\))+)(?:\s+"[^"]*")?\)'

    def __init__(self, link):
        self.link = link
        self.keep: list[str] = []

    def hold(self, text: str) -> str:
        self.keep.append(text)
        return f'\x00{len(self.keep) - 1}\x00'

    def release(self, text: str) -> str:
        while '\x00' in text:
            text = re.sub('\x00(\\d+)\x00', lambda m: self.keep[int(m[1])], text)
        return text

    def formula(self, source: str, display: bool = False) -> str:
        """Simple TeX (letters, indices, a softmax) as HTML."""
        text = source.strip()
        text = re.sub(r'\\operatorname\{(\w+)\}', '\x01\\1\x02', text)
        text = text.replace('\\qquad', '   ').replace('\\,', ' ')
        text = re.sub(r'\\sqrt\{([^{}]+)\}', r'√\1', text)
        text = html.escape(text)
        text = re.sub(r'_\{([^{}]+)\}|_(\w)', lambda m: f'<sub>{m[1] or m[2]}</sub>', text)
        text = re.sub(r'\^\{([^{}]+)\}|\^(\w)', lambda m: f'<sup>{m[1] or m[2]}</sup>', text)
        if '\\' in text or '{' in text:
            raise SiteError(f'formula not understood: {source}')
        text = re.sub(r'\x01(\w+)\x02|(?<![\w<&/])([A-Za-z])(?![a-z>;])', lambda m: m[1] or f'<i>{m[2]}</i>', text)
        return self.hold(f'<span class="{"eq" if display else "tex"}">{text}</span>')

    def inline(self, text: str) -> str:
        text = re.sub(r'`([^`]+)`', lambda m: self.hold(f'<code>{html.escape(m[1], quote=False)}</code>'), text)
        text = re.sub(r'\$\$(.+?)\$\$', lambda m: self.formula(m[1], True), text, flags=re.S)
        text = re.sub(r'(?<![\w$])\$([^$\n]+?)\$(?![\w$])', lambda m: self.formula(m[1]), text)
        text = self.TAG.sub(lambda m: self.hold(self.tag(m[0])), text)
        text = html.escape(text, quote=False)
        text = re.sub(r'!\[([^\]]*)\]' + self.URL, lambda m: self.hold(self.image(m[1], html.unescape(m[2]))), text)
        text = re.sub(r'\[((?:[^\[\]]|\[[^\[\]]*\])+)\]' + self.URL, lambda m: self.hold(f'<a href="{html.escape(self.link(html.unescape(m[2])))}">') + m[1] + self.hold('</a>'), text)
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text, flags=re.S)
        text = re.sub(r'(?<![\w*])\*([^*\s](?:[^*]*[^*\s])?)\*(?![\w*])', r'<em>\1</em>', text)
        return self.release(text)

    def tag(self, tag: str) -> str:
        if tag.startswith('<!--'):
            return ''
        tag = re.sub(r'\s(?:width|align)="[^"]*"', '', tag)
        image = tag.startswith('<img')
        return re.sub(r'\b(src|href)="([^"]+)"', lambda m: f'{m[1]}="{html.escape(self.link(html.unescape(m[2]), image=image))}"', tag)

    def image(self, alt: str, url: str) -> str:
        return f'<img src="{html.escape(self.link(url, image=True))}" alt="{html.escape(html.unescape(alt))}">'

    def render(self, text: str) -> str:
        lines = text.replace('\r\n', '\n').split('\n')
        out, i = [], 0
        start = re.compile(r'(#{1,6} |[-*] |\d+\. |\||>|```|---\s*$|<!--)')
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
            elif line.startswith('```'):
                j = i + 1
                while j < len(lines) and not lines[j].startswith('```'):
                    j += 1
                out.append('<pre><code>' + html.escape('\n'.join(lines[i + 1:j]), quote=False) + '</code></pre>')
                i = j + 1
            elif re.match(r'#{1,6} ', line):
                level = len(line) - len(line.lstrip('#'))
                title = line[level:].strip()
                anchor = re.sub(r'[^\w -]', '', re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', title).lower()).strip().replace(' ', '-')
                level = min(max(level, 2), 3)
                out.append(f'<h{level} id="{anchor}">{self.inline(title)}</h{level}>')
                i += 1
            elif re.match(r'---\s*$', line):
                i += 1
            elif line.startswith('|'):
                j = i
                while j < len(lines) and lines[j].startswith('|'):
                    j += 1
                out.append(self.table(lines[i:j]))
                i = j
            elif re.match(r'([-*]|\d+\.) ', line):
                kind = 'ol' if line[0].isdigit() else 'ul'
                items, item = [], None
                while i < len(lines):
                    m = re.match(r'([-*]|\d+\.) (.*)', lines[i])
                    if m:
                        items.append([m[2]])
                    elif lines[i].strip() and (lines[i].startswith(' ') or not start.match(lines[i])):
                        items[-1].append(lines[i].strip())
                    else:
                        break
                    i += 1
                out.append(f'<{kind}>' + ''.join(f'<li>{self.inline(chr(10).join(x))}</li>' for x in items) + f'</{kind}>')
            elif line.startswith('>'):
                j = i
                while j < len(lines) and lines[j].startswith('>'):
                    j += 1
                out.append('<blockquote>' + self.render('\n'.join(x[1:].strip() for x in lines[i:j])) + '</blockquote>')
                i = j
            else:
                j = i + 1
                while j < len(lines) and lines[j].strip() and not start.match(lines[j]):
                    j += 1
                body = self.inline('\n'.join(lines[i:j])).strip()
                if re.fullmatch(r'(?:<a [^>]*>)?<img [^>]*>(?:</a>)?', body) or re.fullmatch(r'<p[^>]*>.*<img .*</p>', body, re.S):
                    body = re.sub(r'^<p[^>]*>|</p>$', '', body)
                    out.append(self.figure(body))
                elif body:
                    out.append(body if body.startswith(('<p', '<details', '<div')) else f'<p>{body}</p>')
                i = j
        return '\n'.join(out)

    @staticmethod
    def figure(image: str) -> str:
        """The picture, a link to the full-size original, and its description as caption."""
        source = re.search(r'src="fig:([^"]+)"', image)
        alt = re.search(r'alt="([^"]*)"', image)
        if source and not image.startswith('<a'):
            image = f'<a href="gh:{source[1]}" aria-label="Open the full-size figure">{image}</a>'
        return f'<figure>{image}<figcaption>{alt[1] if alt else ""}</figcaption></figure>'

    def table(self, lines: list) -> str:
        rows = [[c.strip().replace('\x03', '|') for c in re.split(r'(?<!\\)\|', l.strip().strip('|').replace('\\|', '\x03'))] for l in lines]
        rule = next((k for k, r in enumerate(rows) if all(re.fullmatch(r':?-+:?', c) for c in r)), None)
        right = [c.endswith(':') and not c.startswith(':') for c in rows[rule]] if rule is not None else []
        head = rows[:rule] if rule is not None else []
        body = rows[rule + 1:] if rule is not None else rows

        def row(cells, tag):
            return '<tr>' + ''.join(f'<{tag}{" class=r" if k < len(right) and right[k] else ""}>{self.inline(c)}</{tag}>' for k, c in enumerate(cells)) + '</tr>'
        return '<div class="scroll"><table>' + (f'<thead>{"".join(row(r, "th") for r in head)}</thead>' if head else '') + f'<tbody>{"".join(row(r, "td") for r in body)}</tbody></table></div>'


class Readme:
    """weeks/<unit>/README.md without its GitHub navigation, and what the site needs from it."""

    def __init__(self, site: Site, unit: dict):
        self.site, self.unit = site, unit
        extra = site.site['units'].get(unit['id'], {})
        text = re.sub(r'<!--.*?-->', '', _text(unit['page']), flags=re.S)
        text = '\n'.join(l for l in text.split('\n') if not l.startswith('[Course home](') and not l.startswith('# '))
        self.text = re.sub(r'\n{3,}', '\n\n', text).strip()
        plain = (' '.join(p.split()) for p in re.split(r'\n\s*\n', self.text))
        self.intro = extra.get('intro') or next((p for p in plain if p and '](' not in p and re.match(r'[A-Z]', p)), unit['title'])
        pictures = re.findall(r'!\[[^\]]*\]\(([^)\s]+)\)|<img src="([^"]+)"', self.text)
        self.crop = '@' + ','.join(f'{v:g}' for v in extra['crop']) if extra.get('crop') else ''
        self.image = extra.get('image') or next((self.path(a or b) for a, b in pictures if '://' not in a + b), None)
        self.result = extra.get('result')
        # lecture files, in the order of the guide
        titles = {row['path']: row['title'] for row in site.lectures}
        self.lectures = []
        for url in re.findall(r'\]\(((?:\.\./)+lectures/[^)\s]+\.(?:pdf|pptx))\)', text):
            path = self.path(url)
            title = titles.get(path) or ('PowerPoint' if path.endswith('.pptx') else 'Slides')
            if path not in [p for _, p in self.lectures]:
                self.lectures.append((title, path))
        self.lectures += [tuple(x) for x in extra.get('slides', [])]
        # notebooks: the lines of the table, or the first one that the guide names
        self.notebooks = list(dict.fromkeys(self.path(u) for u in re.findall(r'\[Open notebook\]\(([^)\s]+\.ipynb)\)', text)))
        if not self.notebooks:
            self.notebooks = [self.path(u) for u in re.findall(r'\]\(((?:\.\./)+notebooks/[^)\s]+\.ipynb)\)', text) if unit['page'].split('/')[1] + '/' in u][:1]
        self.colab = set(re.findall(r'colab\.research\.google\.com/github/Ehsan-Roohi/FlowMLLab/blob/main/([^)\s"]+\.ipynb)', text))

    def lecture_names(self) -> list:
        """(name, path): "Lecture" for the only notes of a week, "Lecture: title" when there are several"""
        notes = [p for _, p in self.lectures if p.endswith('.pdf') and '/slides/' not in p]
        return [(title if path not in notes else 'Lecture' if len(notes) == 1 else f'Lecture: {title}', path) for title, path in self.lectures]

    def notebook_link(self) -> str:
        path = self.notebooks[0]
        return ('colab:' if path in self.colab else 'gh:') + path

    def path(self, url: str) -> str:
        return posixpath.normpath(posixpath.join(posixpath.dirname(self.unit['page']), unquote(urlsplit(url).path)))

    def link(self, url: str, image: bool = False) -> str:
        """A link of the guide, as seen from the website."""
        parts = urlsplit(url)
        if parts.scheme or url.startswith('#'):
            return 'site:' + url[len(SITE_URL):] if url.startswith(SITE_URL) else url
        path = self.path(url)
        fragment = '#' + parts.fragment if parts.fragment else ''
        if image:
            return 'fig:' + path
        for unit in self.site.units:
            if path in (unit['page'], posixpath.dirname(unit['page'])):
                return 'site:' + self.site.unit_address(unit) + fragment
        if path == 'README.md':
            return 'site:'
        if path in ('weeks', 'weeks/README.md'):
            return 'site:course/'
        if path in self.site.pages or path.startswith('lectures/slides/') or path in self.site.site['published_media']:
            return 'pub:' + path
        return 'gh:' + path + fragment


def unit_page(site: Site, unit: dict, before, after) -> tuple:
    readme = site.readme(unit)
    body = Markdown(readme.link).render(readme.text)
    part = next(p for p in site.site['parts'] if unit['id'] in p['units'])
    buttons = []
    for name, path in readme.lecture_names():
        buttons.append(f'<a class="btn" href="pub:{path}">{html.escape(name)} <small>{site.file_note(path).replace("PowerPoint, ", "")}</small></a>')
    if len(readme.notebooks) == 1:
        where = 'opens in Colab' if readme.notebooks[0] in readme.colab else 'on GitHub'
        buttons.append(f'<a class="btn" href="{readme.notebook_link()}">Notebook <small>{where}</small></a>')
    elif readme.notebooks:
        buttons.append(f'<a class="btn" href="#lecture-and-notebooks">{len(readme.notebooks)} notebooks</a>')
    if readme.result:
        buttons.append(f'<a class="btn" href="site:{readme.result}">Results</a>')
    if buttons:
        buttons[0] = buttons[0].replace('class="btn"', 'class="btn pri"')
    films = ''.join(site.film_line(f) for f in site.films_of(unit))
    facts = f'''<aside class="facts" aria-label="Before you start"><dl><dt>You need</dt><dd>{html.escape(unit['prerequisites'])}</dd><dt>Runs as</dt><dd>{html.escape(unit['mode'])}</dd><dt>Computing time</dt><dd>{html.escape(unit['compute_estimate'])} <span class="muted">(planning estimate, not measured for this version)</span></dd><dt>Please note</dt><dd>{html.escape(unit['execution_status'])}</dd></dl><p><a href="gh:{unit['setup']}">Setup guide</a> · <a href="gh:{unit['page']}">This page on GitHub</a></p></aside>'''
    steps = [f'<a href="site:{site.unit_address(u)}"><span>{arrow.format(u["id"])}</span>{html.escape(u["title"])}</a>' if u else '<span></span>' for u, arrow in ((before, '← Week {}'), (after, 'Week {} →'))]
    text = f'''<p class="crumbs"><a href="site:course/">Course</a> › <a href="site:course/#{part['id']}">{part['weeks']}: {html.escape(part['title'])}</a></p>
<h1><span class="wk">Week {unit['id']}</span>{html.escape(unit['title'])}</h1>
<p class="lede">{html.escape(readme.intro)}</p>
<p class="btns">{''.join(buttons)}</p>
{films}<div class="unit"><div class="prose">
{body}
</div>{facts}</div>
<nav class="steps" aria-label="Neighboring weeks">{''.join(steps)}</nav>'''
    return dict(title=f'Week {unit["id"]}: {unit["title"]}', description=f'Week {unit["id"]} of the course AI in Fluid Mechanics. {readme.intro}', under='course'), text


def build(out: Path, inventory: dict) -> Site:
    site = Site(out, inventory)
    site.build()
    return site
