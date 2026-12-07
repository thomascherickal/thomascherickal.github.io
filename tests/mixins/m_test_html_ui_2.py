from mixins._common import *

class TestHTMLUISuiteMixin2:
    @classmethod
    def setUpClass(cls):
        cls.pages = discover_html_pages()
        cls.raw_html = {}
        cls.soups = {}
        for rel in cls.pages:
            path = os.path.join(REPO_DIR, rel)
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            cls.raw_html[rel] = raw
            cls.soups[rel] = BeautifulSoup(raw, HTML_PARSER)

