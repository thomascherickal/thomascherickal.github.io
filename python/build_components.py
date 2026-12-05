#!/usr/bin/env python3
"""
build_components.py - Build-time component includer for thomascherickal.github.io.
Extracts <nav> from header.html and <footer> from footer.html,
and replaces iframes or existing build-time include blocks across all HTML pages.
Supports --watch to monitor header.html and footer.html for automatic updates.
"""

import glob
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

HEADER_SRC = os.path.join(REPO_DIR, "header.html")
FOOTER_SRC = os.path.join(REPO_DIR, "footer.html")
COMPONENTS_DIR = os.path.join(REPO_DIR, "templates", "components")
PARTIAL_COMPONENTS = {
    "FAVICONS": "head-favicons.html",
    "PORTFOLIO_CTA": "portfolio-cta.html",
    "MERMAID_INIT": "mermaid-init.html",
}


def _load_partial_components():
    loaded = {}
    if not os.path.isdir(COMPONENTS_DIR):
        return loaded
    for token, fname in PARTIAL_COMPONENTS.items():
        fpath = os.path.join(COMPONENTS_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                loaded[token] = f.read().strip("\n")
    return loaded


def _adjust_partial_paths(html: str, is_subdir: bool) -> str:
    if not is_subdir:
        return html
    html = re.sub(r'src="(?!https?://|\.\./|data:)([^"]+)"', r'src="../\1"', html)
    html = re.sub(r'href="(?!(?:https?://|mailto:|#|\.\./))([^"]+)"', r'href="../\1"', html)
    return html

def extract_nav(header_content: str) -> str:
    match = re.search(r'(<nav\b[\s\S]*?</nav>)', header_content, re.IGNORECASE)
    if not match:
        raise ValueError("Could not find <nav> tag in header.html")
    return match.group(1).strip()

def extract_footer(footer_content: str) -> str:
    match = re.search(r'(<footer\b[\s\S]*?</footer>)', footer_content, re.IGNORECASE)
    if not match:
        raise ValueError("Could not find <footer> tag in footer.html")
    return match.group(1).strip()

def build():
    with open(HEADER_SRC, "r", encoding="utf-8") as f:
        nav_html = extract_nav(f.read())

    with open(FOOTER_SRC, "r", encoding="utf-8") as f:
        footer_html = extract_footer(f.read())
    partials = _load_partial_components()
    partial_patterns = {
        tok: re.compile(rf'([ \t]*<!-- START:{tok} -->[\s\S]*?<!-- END:{tok} -->)')
        for tok in partials
    }
    header_block = f"  <!-- START:HEADER -->\n  {nav_html}\n  <!-- END:HEADER -->"
    footer_block = f"    <!-- START:FOOTER -->\n    {footer_html}\n    <!-- END:FOOTER -->"

    # Regex patterns for iframe or existing include block
    header_pattern = re.compile(
        r'([ \t]*<!-- START:HEADER -->[\s\S]*?<!-- END:HEADER -->|[ \t]*<iframe\s+src="header\.html"[\s\S]*?</iframe>)',
        re.IGNORECASE
    )
    footer_pattern = re.compile(
        r'([ \t]*<!-- START:FOOTER -->[\s\S]*?<!-- END:FOOTER -->|[ \t]*<iframe\s+src="footer\.html"[\s\S]*?</iframe>)',
        re.IGNORECASE
    )

    html_files = sorted(
        glob.glob(os.path.join(REPO_DIR, "*.html")) +
        glob.glob(os.path.join(REPO_DIR, "business-services", "*.html")) +
        glob.glob(os.path.join(REPO_DIR, "gemini-training", "*.html")) +
        glob.glob(os.path.join(REPO_DIR, "claude-training", "*.html")) +
        glob.glob(os.path.join(REPO_DIR, "pricing", "*.html")) +
        glob.glob(os.path.join(REPO_DIR, "portfolio", "*.html"))
    )
    excluded = {
        os.path.abspath(HEADER_SRC),
        os.path.abspath(FOOTER_SRC),
        os.path.abspath(os.path.join(REPO_DIR, "portfolio", "index.html")),
    }

    updated_count = 0
    for file_path in html_files:
        if os.path.abspath(file_path) in excluded:
            continue
        if os.path.basename(file_path).startswith("google43d"):
            continue
        if "footer" in os.path.basename(file_path).lower():
            continue

        is_subdir = os.path.dirname(os.path.abspath(file_path)) != os.path.abspath(REPO_DIR)

        if is_subdir:
            # Adjust paths in nav and footer for pages in subdirectories
            subdir_nav = nav_html
            # Replace assets/, css/, and root html links that don't already have ../
            subdir_nav = re.sub(r'src="(?!https?://|/|\.\./|data:)([^"]+)"', r'src="../\1"', subdir_nav)
            subdir_nav = re.sub(r'href="(?!(?:https?://|mailto:|#|/|\.\./|business-services/|google/|claude/))([^"]+)"', r'href="../\1"', subdir_nav)
            subdir_nav = subdir_nav.replace('href="business-services/', 'href="../business-services/')
            subdir_nav = subdir_nav.replace('href="gemini-training/', 'href="../gemini-training/')
            subdir_nav = subdir_nav.replace('href="claude-training/', 'href="../claude-training/')
            subdir_nav = subdir_nav.replace('href="portfolio/', 'href="../portfolio/')

            subdir_footer = footer_html
            subdir_footer = re.sub(r'src="(?!https?://|/|\.\./|data:)([^"]+)"', r'src="../\1"', subdir_footer)
            subdir_footer = re.sub(r'href="(?!(?:https?://|mailto:|#|/|\.\./))([^"]+)"', r'href="../\1"', subdir_footer)

            file_header_block = f"  <!-- START:HEADER -->\n  {subdir_nav}\n  <!-- END:HEADER -->"
            file_footer_block = f"    <!-- START:FOOTER -->\n    {subdir_footer}\n    <!-- END:FOOTER -->"
            components_script = '<script src="../components.js"></script>\n'
        else:
            file_header_block = header_block
            file_footer_block = footer_block
            components_script = '<script src="components.js"></script>\n'

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if header_pattern.search(content):
            new_content = header_pattern.sub(file_header_block, content)
        elif "<body" in content:
            skip_match = re.search(r'(<a\s+[^>]*class="skip-link"[^>]*>[\s\S]*?</a>)', content, re.IGNORECASE)
            if skip_match:
                new_content = content[:skip_match.end()] + "\n" + file_header_block + content[skip_match.end():]
            else:
                body_match = re.search(r'(<body\b[^>]*>)', content, re.IGNORECASE)
                new_content = content[:body_match.end()] + "\n" + file_header_block + content[body_match.end():]
        else:  # pragma: no cover
            new_content = content

        if footer_pattern.search(new_content):
            footer_match = footer_pattern.search(new_content)
            main_close_pos = new_content.rfind("</main>")
            if main_close_pos != -1 and footer_match.start() < main_close_pos:
                # Footer was inside <main>! Remove it from inside <main> and re-place outside </main>
                new_content = footer_pattern.sub("", new_content)
                main_close = new_content.rfind("</main>") + len("</main>")
                new_content = new_content[:main_close] + "\n" + file_footer_block + "\n" + new_content[main_close:]
            else:
                new_content = footer_pattern.sub(file_footer_block, new_content)
        else:
            if "</main>" in new_content:
                main_close = new_content.rfind("</main>") + len("</main>")
                new_content = new_content[:main_close] + "\n" + file_footer_block + "\n" + new_content[main_close:]
            elif "</body>" in new_content:
                body_close = new_content.rfind("</body>")
                new_content = new_content[:body_close] + "\n" + file_footer_block + "\n" + new_content[body_close:]

        # Clean up obsolete inline Mermaid UMD scripts in <head> if present
        legacy_mermaid_pattern = re.compile(
            r'(?:[ \t]*<!--[^\n]*?[Mm]ermaid[^\n]*?-->\s*)?<script[^>]*?mermaid@(?:10|11)[^>]*?>\s*</script>(?:\s*<script>[\s\S]*?</script>)?\s*',
            re.IGNORECASE
        )
        if legacy_mermaid_pattern.search(new_content):
            new_content = legacy_mermaid_pattern.sub('', new_content)

        # Ensure correct components.js script tag
        if is_subdir:
            new_content = re.sub(r'<script\s+src="(?:\./)?components\.js"></script>', '<script src="../components.js"></script>', new_content)
        else:
            new_content = re.sub(r'<script\s+src="\.\./components\.js"></script>', '<script src="components.js"></script>', new_content)

        if "components.js" not in new_content and "</body>" in new_content:
            body_close = new_content.rfind("</body>")
            new_content = new_content[:body_close] + components_script + new_content[body_close:]

        # Sync reusable partial components from templates/components/*.html
        for tok, raw_partial in partials.items():
            pat = partial_patterns[tok]
            if pat.search(new_content):
                rendered_partial = _adjust_partial_paths(raw_partial, is_subdir)
                block = f"  <!-- START:{tok} -->\n{rendered_partial}\n  <!-- END:{tok} -->"
                new_content = pat.sub(lambda _m, b=block: b, new_content)



        if new_content != content:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(new_content)
            updated_count += 1
            print(f"Included components in: {os.path.basename(file_path)}")
        else:
            print(f"No changes needed: {os.path.basename(file_path)}")

    print(f"\nBuild complete. Successfully updated {updated_count} HTML files.")
    
    try:
        ssot_dir = os.path.join(REPO_DIR, "python", "ssot")
        if REPO_DIR not in sys.path:
            sys.path.insert(0, REPO_DIR)
        from python.ssot import render as ssot_render
        from python.ssot import export_site_data as ssot_export
        ssot_render.main([])
        ssot_export.export_site_data()
    except Exception as e:
        print(f"Warning: SSOT render/export step failed: {e}")

    try:
        import sync_schemas
        sync_schemas.sync_html_to_schemas()
    except Exception as e:
        print(f"Warning: HTML to schema sync step failed: {e}")

    try:
        import md_html_sync
        md_html_sync.run_sync()
    except Exception as e:
        print(f"Warning: MD-HTML sync step failed: {e}")

    try:
        import generate_metrics
        generate_metrics.generate_metrics()
    except Exception as e:
        print(f"Warning: Metrics generation step failed: {e}")

    try:
        import sync_og_card
        sync_og_card.sync_og_card()
    except Exception as e:
        print(f"Warning: OG card sync step failed: {e}")

def watch():
    import time
    print(f"Watching {os.path.basename(HEADER_SRC)} and {os.path.basename(FOOTER_SRC)} for changes... (Press Ctrl+C to stop)")
    last_mtimes = {
        HEADER_SRC: os.path.getmtime(HEADER_SRC) if os.path.exists(HEADER_SRC) else 0,
        FOOTER_SRC: os.path.getmtime(FOOTER_SRC) if os.path.exists(FOOTER_SRC) else 0,
    }
    try:
        while True:
            time.sleep(1)
            changed = False
            for path in [HEADER_SRC, FOOTER_SRC]:
                if os.path.exists(path):
                    mtime = os.path.getmtime(path)
                    if mtime != last_mtimes.get(path, 0):
                        last_mtimes[path] = mtime
                        changed = True
            if changed:
                print(f"\n[{time.strftime('%X')}] Change detected in header or footer! Rebuilding...")
                build()
    except KeyboardInterrupt:
        print("\nComponent watcher stopped.")

if __name__ == "__main__":  # pragma: no cover
    if "--watch" in sys.argv:
        build()
        watch()
    else:
        build()
