"""Render the static English homepage from the translations in website/index.html."""

from html import escape
from html.parser import HTMLParser
from pathlib import Path


SITE = Path(__file__).resolve().parents[1] / "website"


class EnglishPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.translated_tag = None
        self.raw_text = False

    def handle_starttag(self, tag, attributes):
        if self.translated_tag:
            raise ValueError(f"data-en expects plain text inside <{self.translated_tag}>")
        attrs = dict(attributes)
        text = attrs.get("data-en")
        for source, target in (("data-aria-en", "aria-label"), ("data-content-en", "content")):
            if source in attrs:
                attrs[target] = attrs[source]
        for key in ("href", "src"):
            value = attrs.get(key, "")
            if value.startswith("./"):
                attrs[key] = "../" + value[2:]
        if tag == "html":
            attrs["lang"] = "en"
        if attrs.get("rel") == "canonical":
            attrs["href"] = attrs["href"].rstrip("/") + "/en/"

        classes = attrs.get("class", "").split()
        if "doc-link" in classes or "model-doc" in classes:
            guide = attrs["href"].split("#", 1)[0].replace("/README.md", "/README.en.md")
            attrs["href"] = guide + ("#3-create-an-offline-rust-project" if "model-doc" in classes else "")
        if "brand" in classes and "aria-label" in attrs:
            attrs["aria-label"] = "XiyiML"
        if attrs.get("id") == "language":
            attrs.update(href="../", lang="zh-CN")
            attrs["aria-label"] = "切换至简体中文"
            text = "中文"

        fields = [key if val is None else f'{key}="{escape(val)}"' for key, val in attrs.items()]
        self.parts.append("<" + " ".join([tag, *fields]) + ">")
        if text is not None:
            self.parts.append(escape(text, quote=False))
            self.translated_tag = tag
        self.raw_text = tag in ("script", "style")

    def handle_endtag(self, tag):
        if self.translated_tag and self.translated_tag != tag:
            raise ValueError(f"Expected </{self.translated_tag}>, found </{tag}>")
        self.parts.append(f"</{tag}>")
        self.translated_tag = None
        self.raw_text = False

    def handle_data(self, data):
        if not self.translated_tag:
            self.parts.append(data if self.raw_text else escape(data, quote=False))

    def handle_decl(self, decl):
        self.parts.append(f"<!{decl}>")

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")


if __name__ == "__main__":
    parser = EnglishPage()
    parser.feed((SITE / "index.html").read_text("utf-8"))
    parser.close()
    destination = SITE / "en/index.html"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("".join(parser.parts), encoding="utf-8", newline="\n")
