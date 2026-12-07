# Xingyuming Liu's Personal Homepage

Personal academic homepage and blog built with [Hugo](https://gohugo.io/), deployed automatically to [starrliu.github.io](https://starrliu.github.io) via GitHub Actions.

## Local Development

```bash
hugo server -D
```

Production build:

```bash
hugo --gc --minify
```

## Content Structure

- `content/_index.md` — Homepage biography
- `data/profile.yaml` — Profile metadata, social links, news, education, and service
- `data/publications.yml` — Publications list (sorted automatically by `date` descending)
- `content/posts/` — Blog posts (supports `$...$` and `$$...$$` LaTeX math rendered to MathML at build time)
- `static/` — Static assets (avatar, publication thumbnails, post images, self-hosted Literata font)
- `layouts/` & `assets/` — Custom editorial theme with light/dark mode and client-side blog search
