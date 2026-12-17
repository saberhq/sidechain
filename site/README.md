# site/ — saberh.com/sidechain

Sidechain's public page: the scored submissions, what the project is, and the write-ups. A sibling of
[saberh.com](https://saberh.com): the same type and colours, its own wordmark and layout. Written and previewed in
this repo, published by saberh.com's deploy (§ How it deploys). Notes: `private/code-notes/site/README.md.md`.

## How it is built

Themeless [Hugo](https://gohugo.io/). Every template is in `layouts/`; every colour, size and font comes from the
four token files in `assets/tokens/`. `assets/site.css` builds on them: the `sq-` rules are saberh.com's chrome
carried over, the `sc-` rules are Sidechain's additions. The accent is carmine, `--accent-2` in the tokens, which
`site.css` re-points `--accent` at; re-measure contrast before changing a colour (4.5:1 for text on its ground).

**The kit.** The header, the footer, the post page, the post card and the share cards are saberh.com's, shared word
for word with it: the tokens, the fonts in `assets/fonts/` (served at `/sidechain/fonts/`), `assets/header.css`, `assets/footer.css`, `assets/post.css`, `assets/post-card.css`,
`assets/share-card.css`, `data/header.yaml`, `data/areas.yaml`, `layouts/_partials/saberhq/` and
`../scripts/share-cards`. saberh.com holds the originals; these are copies, never edited here.
`../scripts/kit-pull` copies them from saberh.com's latest release and records it in `kit.lock.json`; it refuses
while a file in saberh.com's shared folders is in none of its lists. `../tests/test_site_kit.py` fails when a copy
differs from that release or from the lock. `post-card.css` and `post.css` load before `site.css`, so this site's rules override them; `header.css`
loads after it. The kit reads `params.area`, `params.contentHistory`, `params.newTab`, `params.contentLicense` and the
`menus.after` mailto line in `hugo.toml`; the build sets `params.version` to the kit's release from `kit.lock.json`.

```
site/
├── hugo.toml              baseURL carries the /sidechain/ path
├── content/_index.md      landing page copy + the front matter the sections read
├── content/posts/         write-ups (markdown; see archetypes/posts.md)
├── content/*.md           standalone pages: the models page, the control-cells page
├── data/                  submissions.json — generated, see below; header.yaml + areas.yaml — the kit; share.json — the share cards
├── layouts/               home, posts list, post, 404; partials (saberhq/ is the kit), render hooks, shortcodes
├── assets/                tokens/ + fonts/ + header.css, post.css, post-card.css, share-card.css (the kit); site.css, standing.js, controls.js; data/field.json — generated; share/ — the drawn cards
└── static/                favicon (scripts/wordmark.py); data/controls/ — generated
```

## Working on it

```bash
../scripts/preview.sh                   # BOTH public surfaces: this site AND the GitHub README
hugo server --source site --port 1414   # http://localhost:1414/sidechain/  (live reload)
hugo --source site --minify             # builds into site/public/ (gitignored)

hugo new --source site posts/my-post.md          # a draft post from the archetype
hugo server -D --source site --port 1414         # preview drafts too
uv run python scripts/wordmark.py            # README wordmark + favicon
uv run python scripts/banner.py photo.jpg --slug my-post   # post banner from a photo
uv run python scripts/banner.py photo.jpg --social site/content/photo.jpg   # a page's link-preview picture from a photo
scripts/share-cards --root site              # draw the share cards in data/share.json that are missing or stale
scripts/kit-pull --check                     # is the kit still saberh.com's? (without --check: copy it in)
scripts/site-build --out DIR/sidechain       # the build saberh.com's deploy runs to serve these pages
uv run python scripts/chroma_css.py          # code-block styles, after a Hugo upgrade
```

The preview runs on port 1414 (also in `.claude/launch.json`) because saberh.com's `hugo server` owns 1313.

## For search engines and agents

Every page carries one JSON-LD block (`layouts/_partials/jsonld.html`): the author, the site, the code, and the page as
a `WebPage`, `CollectionPage`, `BlogPosting` or, on the control-cells page, a `Dataset`. The build also writes
`llms.txt` (`layouts/home.llms.txt`) and an `index.md` beside each page's `index.html` (`layouts/page.markdown.md`; a
shortcode used in a page needs a `*.markdown.md` twin). saberh.com's deploy sends the pages it changed to the IndexNow
search engines. `../tests/test_site_seo.py` checks the built pages and `../scripts/indexnow.py`'s key and payload.

## Link previews

The picture a link to a page shows when it is posted or sent (`og:image`, `layouts/_partials/share.html`):

1. **The page's own picture**: the first file under `images:` in its front matter, a file beside the page, with
   `images_alt:` (a post: `image_alt:`) as its description. `scripts/banner.py photo.jpg --social FILE` cuts one from
   a photo at 1200x627 with EXIF stripped; `--offset 0..100` slides the crop. The landing page takes one the same
   way, as two lines in `content/_index.md` and the file in `content/`.
2. **Else the share card**: the card in `data/share.json` whose `path` starts the page's address, the longest one.
   `scripts/share-cards --root site` draws each card to `assets/share/<key>.png` (it needs Google Chrome and the
   network); `--sheet DIR` also writes a page that shows them. The pictures are committed, and
   `../tests/test_site_kit.py` fails when one is older than its words.

The picture's address ends in `?v=` and a hash of the file. LinkedIn's
[Post Inspector](https://www.linkedin.com/post-inspector/) refreshes the preview LinkedIn has stored for an address.

## Posts and pages

A post goes in `content/posts/`, as a plain file or as a page bundle with its images beside it:

```
content/posts/my-post.md              # plain post
content/posts/my-post/index.md        # page bundle: put its images beside it
content/posts/my-post/chart.png       #   and reference them as ![x](chart.png)
```

Front matter: `title`, `date`, `description` (the card text and the search snippet), `draft`, optional `short`,
`image` (with `image_alt`, and `image_light`, `image_light_alt`, `caption_light` for a light-theme photo), `caption`,
`links`, and `lastmod` (set it when a published post is edited; the post then prints "updated <date>" linked to the
file's history). A ```mermaid fence renders as a diagram, and `{{</* corpus */>}}` drops in the
corpus-coverage figure. `{{</* carousel label="…" caption="…" */>}}`, closed, with one
`{{</* slide src="shot.png" light="shot-light.png" alt="…" */>}}` per picture between, draws a row of the bundle's pictures
with one in view at a time, under one caption (`alt` is required; `light` is the light theme's picture, optional; a
click shows a picture larger over the page). `title_accent: "OR"` in a post's front matter (or a list,
`["OR", "!?"]`) draws those parts of its title in the page's colour, in a serif italic. Any page with `rail: true` in its front matter gets a card in the landing page's rail
(`layouts/_partials/page-card.html`: its `date`, `description`, and optionally `card_title`, `badge` and `cta`); a
`pinned: true` item heads the list.

Two ways a finished post stays invisible, both silent:

- **`draft: true`**: flip it to `false` to publish (`hugo server -D` previews).
- **A `date` in the future (UTC)**: Hugo drops future-dated content, and the site only rebuilds on a push, so the
  post stays missing until the next push after that date. Late-evening US dates are already tomorrow in UTC.

**The photo banner.** `image: cover.jpg` in the front matter, cut to a fixed 5:2 frame by `scripts/banner.py`, which
also strips EXIF and writes `social.jpg`, the 1.91:1 crop for link previews (list it as `images: [social.jpg]`). The
caption is the date the photo was taken (`caption: "2024-11-03"`).

**Links and images.** Write in-site links root-relative (`[posts](/posts/)`): the `/sidechain/` prefix is added at
build time for markdown links and images, **not** for raw HTML `<a>`/`<img>`, which must spell out `/sidechain/…`.

## What is generated

Never hand-edited; each generator's `--check` reports drift without writing.

- **`data/submissions.json` and the README's table**: `scripts/standings.py`, from our submission records and the
  leaderboard snapshots (`python -m sidechain.eval.leaderboard`). An entry's rank is the one in the first snapshot
  that contains it. The models page's table (`{{</* board */>}}`) paints the file's `board`; the rules are in the
  script.
- **`assets/data/field.json`**: the same script; the latest whole-field snapshot: the number of teams, the score at
  rank 100 and Sidechain's row.
- **`data/coverage.json`** (not in the tree; the `corpus` shortcode reads it):
  `uv run python -m sidechain.data.coverage --out site/data/coverage.json`, from the ingest caches.
- **`assets/figures/recipe.svg`**: `uv run python scripts/post_figures.py --out site/assets/figures --post home`; the
  landing page's "How it works" inlines it, and its text is `recipe:` in `content/_index.md`.
- **`static/data/controls/`**: `uv run python scripts/site_controls.py`, field by field, so nothing the control-cells
  page does not draw reaches it, and a string outside the page's vocabulary stops the build. With no data on disk
  the page says so and the build still passes.

The plot and the rows are drawn at build time, so the page reads with scripts off; `assets/standing.js` adds the
plot's readout.

## How it deploys

saberh.com's deploy (`saberhq/saberhq.github.io`) publishes these pages at `saberh.com/sidechain/`, as part of its own
site. It checks out this repo at the commit its `data/sidechain.yaml` names, runs `../scripts/site-build --out
<its build>/sidechain` with Hugo 0.148.2 extended, and serves the result beside its own pages. A push here publishes
nothing: a change goes live when saberh.com moves that pin (`scripts/sidechain pin` in its repo) and ships. A post can
sit here with `draft: false` and stay off the live site until then.

`.github/workflows/site.yml` checks every push and pull request that touches `site/`: the same `site-build` and the
site tests. A missing address under `/sidechain/` shows saberh.com's 404 page.

Dark mode follows saberh.com's: the `saberhq-theme` key in `localStorage`, shared because the two share an origin.
