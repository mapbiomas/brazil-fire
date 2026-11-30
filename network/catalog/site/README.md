# Catalog page on GitHub Pages

`https://mapbiomas.github.io/brazil-fire/catalog/` — the library of Colab notebooks
(one per step, the same for any region), what is code and what is configuration,
the registered campaigns and how to map a new region. Texts in pt/en/es.

- `template.html`: the page; data is injected where it says `/*DATA*/null`.
- `build_site.py`: reads `fire_catalog/library.py` of the newest
  `development/version_XX` and `network/catalog/campaigns/*.json`, writes `app/index.html`.
- `.github/workflows/pages.yml` runs the builder and copies `app/` to `_site/catalog/`.

```
python network/catalog/site/build_site.py           # rebuild after changing notebooks or campaigns
python network/catalog/site/build_site.py --check   # fails if app/index.html is out of date
```
