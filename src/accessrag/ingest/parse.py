import io
import re
from html import unescape


class UnsupportedFileType(Exception):
    pass


SUPPORTED = (".md", ".txt", ".pdf", ".html", ".htm")


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith((".md", ".txt")):
        return data.decode("utf-8", errors="replace")
    if name.endswith((".html", ".htm")):
        html = data.decode("utf-8", errors="replace")
        html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
        html = re.sub(r"(?i)<br\s*/?>|</p>|</h[1-6]>|</li>", "\n", html)
        return unescape(re.sub(r"<[^>]+>", " ", html))
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    raise UnsupportedFileType(filename)
