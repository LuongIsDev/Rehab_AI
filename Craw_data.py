"""
Text Crawler for RAG - saves to raw_data/

Install first:
    pip install playwright beautifulsoup4
    playwright install chromium
"""

import json
import os
from datetime import datetime
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

# ✅ Change this to any URL you want to crawl
path = "https://www.vinmec.com/vie/bai-viet/cac-bai-tap-hit-tho-tot-cho-phoi-vi"

OUTPUT_FOLDER = "raw_data"


def crawl_text(url):
    print(f"Crawling: {url}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="vi-VN",
            viewport={"width": 1280, "height": 800},
        )
        page = context.new_page()
        page.goto(url, wait_until="networkidle", timeout=30000)
        html = page.content()
        browser.close()

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(["script", "style", "nav", "header", "footer",
                               "noscript", "iframe", "form", "button",
                               "figure", "figcaption"]):
        tag.decompose()

    # Metadata
    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""

    desc_tag = soup.find("meta", attrs={"name": "description"})
    description = desc_tag["content"].strip() if desc_tag and desc_tag.get("content") else ""

    author_tag = soup.find("div", class_="div_author")
    author = author_tag.get_text(strip=True) if author_tag else ""

    date_tag = soup.find("i", class_=lambda c: c and "fa-calendar" in c)
    date = ""
    if date_tag:
        nxt = date_tag.find_next(string=True)
        if nxt:
            date = nxt.strip()

    keywords_tag = soup.find("meta", attrs={"name": "keywords"})
    keywords = keywords_tag["content"].strip() if keywords_tag and keywords_tag.get("content") else ""

    parsed = urlparse(url)
    domain = parsed.netloc

    # Main content
    main = (
        soup.find("div", id="ftwp-postcontent")
        or soup.find("article")
        or soup.find("main")
        or soup.find("div", class_="post_info")
        or soup.find("body")
    )

    lines = []
    if main:
        for tag in main.find_all(["h1", "h2", "h3", "p", "li"]):
            text = tag.get_text(separator=" ", strip=True)
            if text and len(text) > 15:
                lines.append(text)

    full_text = "\n\n".join(lines)

    return {
        "metadata": {
            "title": title,
            "description": description,
            "author": author,
            "date_published": date,
            "keywords": keywords,
            "source_url": url,
            "domain": domain,
            "crawled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "chunk_count": len(lines),
            "char_count": len(full_text),
        },
        "full_text": full_text,
    }


def main():
    url = path

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    try:
        result = crawl_text(url)
    except Exception as e:
        print(f"Error: {e}")
        return

    slug = url.rstrip("/").split("/")[-1] or "page"
    out_file = os.path.join(OUTPUT_FOLDER, f"{slug}.json")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Done! Saved to: {out_file}")
    print(f"Title  : {result['metadata']['title']}")
    print(f"Chars  : {result['metadata']['char_count']}")
    print(f"Chunks : {result['metadata']['chunk_count']}")


if __name__ == "__main__":
    main()