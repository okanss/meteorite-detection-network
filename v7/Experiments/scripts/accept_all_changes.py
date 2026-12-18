#!/usr/bin/env python3
"""Accept every tracked change in a .docx, remove comments and highlighting, and write a clean copy.

LibreOffice is not installed here, so this implements Word's 'Accept All Changes' on the XML:
  - <w:del>, <w:moveFrom> (with content) are removed; <w:ins>, <w:moveTo> are unwrapped (content kept);
  - formatting changes (<w:rPrChange>, <w:pPrChange>, <w:tblPrChange>, <w:trPrChange>, <w:tcPrChange>,
    <w:sectPrChange>, <w:numberingChange>) are removed, i.e. the new formatting is kept;
  - a paragraph whose mark is deleted (<w:pPr><w:rPr><w:del/>) is merged into the following paragraph
    (its runs go in front of the next paragraph's runs; the next paragraph's properties survive);
  - table rows marked deleted (<w:trPr><w:del/>) are removed; inserted-row/paragraph markers are dropped;
  - math (<m:oMath>) is handled the same way (deleted <m:r> wrapped in <w:del> removed);
  - comment ranges/references are removed and comments*.xml emptied; <w:highlight> is removed.
Parts processed: document.xml, footnotes.xml, endnotes.xml, headers and footers.

    python3 accept_all_changes.py in.docx out.docx
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def q(n):
    return "{%s}%s" % (W, n)


def unwrap(el):
    parent = el.getparent()
    i = parent.index(el)
    for k, ch in enumerate(list(el)):
        parent.insert(i + k, ch)
    # keep tail text (there is none in WordprocessingML, but be safe)
    parent.remove(el)


def accept(root):
    stats = {}

    def bump(k, n=1):
        stats[k] = stats.get(k, 0) + n

    # 1. deleted table rows
    for tr in list(root.iter(q("tr"))):
        trpr = tr.find(q("trPr"))
        if trpr is not None and trpr.find(q("del")) is not None:
            tr.getparent().remove(tr); bump("deleted rows")
    # 2. paragraphs with deleted marks: merge into the following paragraph
    for p in list(root.iter(q("p"))):
        ppr = p.find(q("pPr"))
        rpr = ppr.find(q("rPr")) if ppr is not None else None
        if rpr is not None and rpr.find(q("del")) is not None:
            nxt = p.getnext()
            while nxt is not None and nxt.tag != q("p"):
                nxt = nxt.getnext() if nxt.tag in (q("bookmarkStart"), q("bookmarkEnd")) else None
            content = [c for c in p if c.tag != q("pPr")]
            if nxt is not None:
                nppr = nxt.find(q("pPr"))
                pos = 1 if nppr is not None else 0
                for k, c in enumerate(content):
                    nxt.insert(pos + k, c)
                p.getparent().remove(p)
                bump("merged paragraphs")
            else:
                rpr.remove(rpr.find(q("del")))
    # 3. remove deletions and moved-from content
    for tag in ("del", "moveFrom"):
        for el in list(root.iter(q(tag))):
            par = el.getparent()
            if par is not None and par.tag in (q("rPr"), q("trPr"), q("tcPr")):
                par.remove(el)  # a marker (inside properties), not content
            elif par is not None:
                par.remove(el); bump(f"removed {tag}")
    # 4. unwrap insertions and moved-to content; drop insertion markers in properties
    for tag in ("ins", "moveTo"):
        for el in list(root.iter(q(tag))):
            par = el.getparent()
            if par is None:
                continue
            if par.tag in (q("rPr"), q("trPr"), q("tcPr")):
                par.remove(el)
            else:
                unwrap(el); bump(f"accepted {tag}")
    for tag in ("moveFromRangeStart", "moveFromRangeEnd", "moveToRangeStart", "moveToRangeEnd"):
        for el in list(root.iter(q(tag))):
            el.getparent().remove(el)
    # 5. formatting changes
    for tag in ("rPrChange", "pPrChange", "tblPrChange", "trPrChange", "tcPrChange", "sectPrChange",
                "numberingChange", "tblGridChange"):
        for el in list(root.iter(q(tag))):
            el.getparent().remove(el); bump(f"removed {tag}")
    # 6. comments and highlighting
    for tag in ("commentRangeStart", "commentRangeEnd"):
        for el in list(root.iter(q(tag))):
            el.getparent().remove(el); bump("comment anchors")
    for el in list(root.iter(q("commentReference"))):
        r = el.getparent()
        r.remove(el)
        if r.tag == q("r") and not [c for c in r if c.tag != q("rPr")]:
            r.getparent().remove(r)
    for el in list(root.iter(q("highlight"))):
        el.getparent().remove(el); bump("highlights")
    # 7. empty runs left behind
    for r in list(root.iter(q("r"))):
        if not [c for c in r if c.tag != q("rPr")]:
            r.getparent().remove(r)
    return stats


def main(src, dst):
    tmp = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(src) as z:
        z.extractall(tmp)
        names = z.namelist()
    total = {}
    for name in names:
        if re.match(r"word/(document|footnotes|endnotes|header\d*|footer\d*)\.xml$", name):
            path = tmp / name
            tree = etree.parse(str(path))
            st = accept(tree.getroot())
            for k, v in st.items():
                total[k] = total.get(k, 0) + v
            tree.write(str(path), xml_declaration=True, encoding="UTF-8", standalone=True)
    # empty the comment parts (keep the files so relationships stay valid)
    cpath = tmp / "word/comments.xml"
    if cpath.exists():
        t = etree.parse(str(cpath))
        r = t.getroot()
        for c in list(r):
            r.remove(c)
        t.write(str(cpath), xml_declaration=True, encoding="UTF-8", standalone=True)
    for extra in ("word/commentsExtended.xml", "word/commentsIds.xml", "word/commentsExtensible.xml"):
        p = tmp / extra
        if p.exists():
            t = etree.parse(str(p)); r = t.getroot()
            for c in list(r):
                r.remove(c)
            t.write(str(p), xml_declaration=True, encoding="UTF-8", standalone=True)
    # turn off revision tracking if it was on
    sp = tmp / "word/settings.xml"
    if sp.exists():
        t = etree.parse(str(sp))
        for el in list(t.getroot().iter(q("trackRevisions"))):
            el.getparent().remove(el)
        t.write(str(sp), xml_declaration=True, encoding="UTF-8", standalone=True)
    dst = Path(dst)
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            if not name.endswith("/"):
                z.write(tmp / name, name)
    shutil.rmtree(tmp)
    print(total)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
