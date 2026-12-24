# The website

The public address is https://ehsan-roohi.github.io/FlowMLLab/ . The repository, article links and stars are not affected by it.

## Where the pages come from

| Page | Source |
|---|---|
| Head, menu and foot of every page | `docs/_frame.html`, `docs/assets/flowmllab.css`, `docs/assets/site.js` |
| Home, course, lab, results, lectures, videos, films, about | `docs/index.html` and `docs/<page>/index.html`: only the text of the page, with a first line `<!-- page {"title": ..., "description": ..., "menu": ...} -->` |
| One page for every unit, `course/<unit>/` | made from `weeks/<unit>/README.md`, `course/catalog.json` and the lectures folder |
| Short texts and pictures on the unit cards, groups of weeks, list of films | `course/site.json` |
| Cavity explorer and the three cavity pages | `docs/assets/cavity-explorer.js`, `results/cavity_startup/`, `results/cavity_continuation/`, `results/cavity_settling/`; built as before |

`qa/site_pages.py` puts the pages together. The file explains at its beginning how a page source can use links to files (`gh:`, `pub:`, `fig:`, `colab:`) and numbers. **No number of a result is typed by hand.** A page source names the file and the entry, for example `{{results/cylinder_cnn/multiscale_cnn_metrics.json | blind.models.prediction.vorticity_relative_l2 | pct1}}`, and the build reads it. If a number, a figure or a file is gone, the build stops with a message and the website stays as it was.

`course/catalog.json` supplies the complete unit sequence, and the build counts notebooks and PDF pages in the checkout, so there is no separate course inventory. A new unit in the catalog gets its page, its card and its place in the lists without further work. An entry in `course/site.json` only adds a better picture and a shorter text.

Old addresses such as `/#catalog` or `/?re=1000#cavity` are sent to the new pages by a small script at the top of `docs/index.html`.

## Automatic publication

`.github/workflows/pages.yml` builds on pushes to `main`, checks the artifact, and deploys through GitHub Pages. Configure the repository's Pages source as **GitHub Actions**. Pull requests build without deploying. Manual dispatch can republish after recovery. If another workflow makes a commit with `GITHUB_TOKEN`, GitHub does not emit a new push workflow; that workflow should dispatch this publisher explicitly using an appropriately authorized credential. Normal maintainer pushes publish automatically.

```sh
python -m pip install -e .
# Install Poppler (pdfinfo) with the system package manager.
python qa/build_site.py --output tmp/pages-site
python qa/check_site.py tmp/pages-site
python -m http.server 8765 --directory tmp/pages-site --bind 127.0.0.1
```

`qa/check_site.py` follows every link, anchor, picture and video inside the site, compares the cavity data with the sources, and checks that every unit of the catalog has its page.

## Interactive cavity

The exporter hash-checks CFD inputs and the frozen selection, model weights and held-out predictions. It generates native-node field images and full-resolution centreline profiles. It performs inference with frozen weights only, never training, selecting a model or running CFD. Pressure and vorticity reuse the established matched-derivative reconstruction. Existing pressure/velocity metrics at Re=1000 and 7500 must reproduce before publication. The webpage labels training, validation and held-out cases; suspect printed Ghia samples remain visible.

The derived artifact lives under ignored `tmp/pages-site`, not in scientific result folders. It is rebuilt from tracked inputs, with `build.json` recording the Git commit and `assets/cavity/manifest.json` recording input hashes and scientific definitions. No separate hosting account, analytics service, API key or GPU is needed. If a verification gate fails, publication stops and the previous successful deployment remains available.
