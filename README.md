# LaserAttention project page

Source of https://hucebot.github.io/LaserAttention/ (the `gh-pages` branch of
[hucebot/LaserAttention](https://github.com/hucebot/LaserAttention)). The code lives on `main`.

Built from the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template),
as for the [Words2Contact page](https://github.com/hucebot/words2contact_website).

## Preview locally

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

## Update the system prompts

The System Prompts section is generated from the prompt file of the code:

```bash
python3 tools/gen_prompts.py ../LaserAttention/laserattention/prompts/prompts_laserattention.json
```

## Layout

```
index.html                  the page
static/css/, static/js/     template styles and scripts (+ laserattention.css)
resources/figures/          figures, rendered from the paper's PDFs
resources/videos/           module animations (looping MP4 and first-frame poster), from the thesis slides
resources/logos/            institution and funder logos
tools/gen_prompts.py        regenerates the System Prompts carousel
```
