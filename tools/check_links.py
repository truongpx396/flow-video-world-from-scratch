"""Try every outside link on learner pages. Runs weekly, because other sites change on their own.

    python tools/check_links.py

A link is broken only if the site says that the page is gone. Sites that block automatic visits,
or are down at the moment, are listed as unsure and do not fail the check.
"""

import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GONE = (404, 410)
PAGES = ("README.md", "CONTRIBUTING.md", "docs/*.md", "leaderboard/README.md")
PAGES += ("chapters/*/README.md", "appendices/*/README.md")


def collect(root: Path) -> dict[str, list[str]]:
    """{link: pages that use it}."""
    links: dict[str, list[str]] = {}
    for pattern in PAGES:
        for path in sorted(root.glob(pattern)):
            text = re.sub(r"^\s*```.*?^\s*```", "", path.read_text("utf-8"), flags=re.S | re.M)
            for link in re.findall(r"\]\((https?://(?:[^\s()]|\([^\s()]*\))+)\)", text):
                pages = links.setdefault(link.split("#")[0], [])
                name = path.relative_to(root).as_posix()
                if name not in pages:
                    pages.append(name)
    return links


def check(link: str, timeout: float = 20) -> str:
    """`ok`, `broken: ...`, or `unsure: ...`."""
    answer = ""
    for method in ("HEAD", "GET"):  # some sites answer only the second kind
        request = urllib.request.Request(
            link, method=method, headers={"User-Agent": "course-link-check"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout):
                return "ok"
        except urllib.error.HTTPError as error:
            answer = f"{'broken' if error.code in GONE else 'unsure'}: {error.code}"
            if error.code == 429:  # too many visits. Do not add another one
                return answer
        except OSError as error:
            answer = f"unsure: {error}"
    return answer


def main() -> int:
    """Check all links, and fail if one is surely broken."""
    links = collect(ROOT)
    with ThreadPoolExecutor(8) as pool:
        answers = dict(zip(links, pool.map(check, links), strict=True))
    for link, answer in answers.items():
        if answer != "ok":
            print(f"{answer} | {link} | {', '.join(links[link])}")
    broken = sum(answer.startswith("broken") for answer in answers.values())
    print(f"{len(links)} links, {broken} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
