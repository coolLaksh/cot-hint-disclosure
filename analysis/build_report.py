"""Rebuild short_research_report.html from the LessWrong draft, keeping its text verbatim.

Save the draft from the LessWrong editor as "Webpage, Complete" into the repo root (it is git-ignored),
then run from the repo root:
  python analysis/build_report.py ["Untitled Draft — LessWrong.html"]

Images in the draft are matched to short_research_report.assets/ by content (run
analysis/post_figures.py first) and embedded, so the report is one self-contained file. Styling is
taken from the current short_research_report.html. Needs beautifulsoup4.
"""
import base64, hashlib, re, sys
from pathlib import Path
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "Untitled Draft — LessWrong.html")
FILES = DRAFT.with_name(DRAFT.stem + "_files")
draft = DRAFT.read_text(encoding="utf-8")
old = (ROOT / "short_research_report.html").read_text(encoding="utf-8")
css = old[old.index("<style>"):old.index("</style>") + len("</style>")]
if "figure.narrow" not in css:
    css = css.replace("</style>", "figure.narrow img { max-width: 440px; margin: 0 auto; }\n</style>")
TITLE = "Small reasoning models hide hint-following more when the hint is their own past answer"

assets = ROOT / "short_research_report.assets"
by_md5 = {hashlib.md5(p.read_bytes()).hexdigest(): p for p in assets.glob("*.png")}
ALT = {
    "fig1_named_vs_silent.png": "Share of flips whose CoT mentions the hint, by hint type, main study and follow-up.",
    "fig4_switch_types.png": "How the CoT switched to the hinted answer: four switch types for each experiment.",
    "fig2_heatmap.png": "Qwen3-4B follow-up: runs out of 5 that gave the hinted answer, 20 questions by hint type.",
    "fig5b_mention_simple.png": "Share of hinted follow-up runs whose CoT mentions the hint, calculation vs not.",
}

soup = BeautifulSoup(draft, "html.parser")
root = soup.select_one("div.LexicalContentEditable-root")
body = BeautifulSoup(str(root), "html.parser").div

# images -> figure with embedded data
for img in body.find_all("img"):
    src = img["src"].split("/")[-1]
    data = (FILES / src).read_bytes()
    asset = by_md5.get(hashlib.md5(data).hexdigest())
    if asset is None:
        sys.exit(f"{src} matches no figure in short_research_report.assets/; rerun analysis/post_figures.py")
    block = img
    while block.parent is not body:
        block = block.parent
    fig = soup.new_tag("figure", attrs={"class": "narrow"} if asset.name == "fig5b_mention_simple.png" else {})
    new = soup.new_tag("img", alt=ALT[asset.name], loading="lazy",
                       src="data:image/png;base64," + base64.b64encode(asset.read_bytes()).decode())
    fig.append(new)
    block.replace_with(fig)

for p in body.select("p.sentinel-paragraph"):
    p.decompose()
for col in body.find_all("colgroup"):
    col.decompose()
for span in body.find_all("span"):
    span.unwrap()
for wrap in body.select("div.table-scrollable-wrapper"):
    wrap.attrs = {"class": ["table-wrap"]}
for td in body.find_all("td"):
    for p in td.find_all("p"):
        p.unwrap()
# first table row -> header
for table in body.find_all("table"):
    first = table.find("tr")
    if "Abrupt and named" in first.get_text():
        continue   # the switch-type definitions table has no header row
    for td in first.find_all("td"):
        td.name = "th"
# headings: draft h1 -> h2, h2 -> h3; plain text with ids
toc = []
for h in body.find_all(["h1", "h2", "h3"]):
    level = {"h1": "h2", "h2": "h3", "h3": "h4"}[h.name]
    text = h.get_text().strip()
    hid = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    h.clear(); h.append(text); h.name = level; h.attrs = {"id": hid}
    if level == "h2":
        toc.append((hid, text))
# strip editor attributes
KEEP = {"figure": {"class"}, "a": {"href"}, "img": {"src", "alt", "loading"}, "li": {"value"}, "div": {"class"}, "h2": {"id"}, "h3": {"id"}, "h4": {"id"}}
for tag in body.find_all(True):
    tag.attrs = {k: v for k, v in tag.attrs.items() if k in KEEP.get(tag.name, set())}
    if tag.name == "div" and tag.get("class") != ["table-wrap"]:
        tag.unwrap()

content = "".join(str(c) for c in body.contents)
content = re.sub(r"<(strong|em)>\s*</\1>", "", content)
nav = '<nav class="toc" aria-label="Contents"><ol>' + "".join(
    f'<li><a href="#{i}">{t}</a></li>' for i, t in toc) + "</ol></nav>"
first_h2 = content.index("<h2")
content = content[:first_h2] + nav + content[first_h2:]

page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{TITLE}</title>{css}</head>'
        f'<body><div class="page"><article><h1 id="title">{TITLE}</h1>\n{content}\n</article>'
        f'<footer>Code, data and logs: <a href="https://github.com/coolLaksh/cot-hint-disclosure">'
        f'github.com/coolLaksh/cot-hint-disclosure</a></footer></div></body></html>\n')
(ROOT / "short_research_report.html").write_text(page, encoding="utf-8")
print("written", len(page), "toc", [t for _, t in toc])
