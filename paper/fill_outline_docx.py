"""Fill chapter 4 and section 6.1 of MTSP论文详细提纲.docx from the markdown draft.

Run: /tmp/docxmerge/bin/python paper/fill_outline_docx.py
Deps (isolated venv, not the project conda env): python-docx, pypandoc-binary.

Pandoc converts the markdown (math -> native OMML, tables, image) into a docx
fragment; this script inserts the fragment under the outline's existing
heading anchors, remapping styles to the outline's 1/21/31 heading styles.
Outline placeholder notes under 4.5/4.6/6.1 are replaced by the prose; every
other chapter is left untouched. Original backed up to /tmp before saving.
"""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import re
import shutil
import tempfile

import pypandoc
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
MD = PAPER / "paper_sections_4_and_6.1.md"
OUTLINE = ROOT / "MTSP论文详细提纲.docx"
BACKUP = Path("/tmp/MTSP论文详细提纲.backup.docx")

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

PLACEHOLDERS = [
    "末代种群中按加权选最优个体；",
    "在这里写归一化的执行细节：末代种群中如何取,公式、示例、量纲消除的说明都放这里；",
    "与 2.3 呼应：2.3 给定义，4.5 给算法执行细节。",
    "各模块时间复杂度的简要分析。",
    "硬件、语言、库；NSGA-III 参数、DRL 参数、权重组合集合（如 (1,0)、(0.7,0.3)、(0.5,0.5)、(0.3,0.7)、(0,1)）；",
    "补一句：所有实验统一采用 2.3/4.5 所述的同一归一化方式，避免读者怀疑中途换了口径。",
]


def para_text(el):
    return "".join(t.text or "" for t in el.findall(".//" + qn("w:t")))


def set_pstyle(el, sid):
    ppr = el.find(qn("w:pPr"))
    if ppr is None:
        ppr = el.makeelement(qn("w:pPr"), {})
        el.insert(0, ppr)
    ps = ppr.find(qn("w:pStyle"))
    if sid is None:
        if ps is not None:
            ppr.remove(ps)
        return
    if ps is None:
        ps = ppr.makeelement(qn("w:pStyle"), {})
        ppr.insert(0, ps)
    ps.set(qn("w:val"), sid)


def get_pstyle(el):
    ps = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    return ps.get(qn("w:val")) if ps is not None else None


def monospace_runs(el, size=None):
    for r in el.findall(".//" + qn("w:r")):
        rpr = r.find(qn("w:rPr"))
        if rpr is None:
            rpr = r.makeelement(qn("w:rPr"), {})
            r.insert(0, rpr)
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = rpr.makeelement(qn("w:rFonts"), {})
            rpr.insert(0, rf)
        rf.set(qn("w:ascii"), "Consolas")
        rf.set(qn("w:hAnsi"), "Consolas")
        if size:
            for tag in ("w:sz", "w:szCs"):
                sz = rpr.find(qn(tag))
                if sz is None:
                    sz = rpr.makeelement(qn(tag), {})
                    rpr.append(sz)
                sz.set(qn("w:val"), str(size))


def main():
    md = MD.read_text(encoding="utf-8")
    md = md[md.index("# 4 静态阶段"):]  # drop drafting title + writing-notes block

    with tempfile.TemporaryDirectory() as td:
        frag_path = Path(td) / "fragment.docx"
        pypandoc.convert_text(
            md, "docx", format="markdown-smart-implicit_figures", outputfile=str(frag_path),
            extra_args=["--resource-path=" + str(PAPER)],
        )
        frag = Document(str(frag_path))
        style_names = {s.style_id: s.name for s in frag.styles}

        # fragment numbering: numId -> {ilvl: numFmt}
        num_fmt = {}
        for part in frag.part.package.iter_parts():
            if part.partname == "/word/numbering.xml":
                import xml.etree.ElementTree as ET
                nr = ET.fromstring(part.blob)
                absn = {
                    a.get(qn("w:abstractNumId")): {
                        l.get(qn("w:ilvl")): (
                            l.find(qn("w:numFmt")).get(qn("w:val"))
                            if l.find(qn("w:numFmt")) is not None else "bullet"
                        )
                        for l in a.findall(qn("w:lvl"))
                    }
                    for a in nr.findall(qn("w:abstractNum"))
                }
                for n in nr.findall(qn("w:num")):
                    aid = n.find(qn("w:abstractNumId")).get(qn("w:val"))
                    num_fmt[n.get(qn("w:numId"))] = absn.get(aid, {})

        if not BACKUP.exists():
            shutil.copy(OUTLINE, BACKUP)
        doc = Document(str(OUTLINE))
        body = doc.element.body

        # clean the 4.4 heading note, then drop fulfilled placeholder notes
        for p in doc.paragraphs:
            if p.text.startswith("4.4 深度强化学习辅助决策模块（"):
                for r in p.runs:
                    r.text = ""
                p.runs[0].text = "4.4 深度强化学习辅助决策模块"
        for p in list(doc.paragraphs):
            if p.text in PLACEHOLDERS:
                p._p.getparent().remove(p._p)

        anchors = {}
        for p in doc.paragraphs:
            if get_pstyle(p._p) in ("1", "21"):
                anchors[p.text.strip()] = p._p

        def find_anchor(text):
            for atext, el in anchors.items():
                if atext.startswith(text) or text.startswith(atext):
                    return el
            return None

        cursor = None
        pending_caption = False

        def insert(el):
            nonlocal cursor
            if cursor is None:
                body.insert(0, el)
            else:
                cursor.addnext(el)
            cursor = el

        for child in list(frag.element.body):
            tag = child.tag
            if tag == qn("w:sectPr"):
                continue
            if tag == qn("w:tbl"):
                tbl = deepcopy(child)
                tblpr = tbl.find(qn("w:tblPr"))
                borders = tblpr.makeelement(qn("w:tblBorders"), {})
                for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                    e = borders.makeelement(qn("w:" + edge), {})
                    e.set(qn("w:val"), "single")
                    e.set(qn("w:sz"), "4")
                    e.set(qn("w:color"), "808080")
                    borders.append(e)
                tblpr.append(borders)
                for cellp in tbl.findall(".//" + qn("w:p")):
                    cps = cellp.find(qn("w:pPr") + "/" + qn("w:pStyle"))
                    if cps is not None:
                        cps.getparent().remove(cps)
                first = tbl.find(qn("w:tr"))
                if first is not None:
                    for r in first.findall(".//" + qn("w:r")):
                        rpr = r.find(qn("w:rPr"))
                        if rpr is None:
                            rpr = r.makeelement(qn("w:rPr"), {})
                            r.insert(0, rpr)
                        if rpr.find(qn("w:b")) is None:
                            rpr.append(rpr.makeelement(qn("w:b"), {}))
                insert(tbl)
                pending_caption = False
                continue
            if tag != qn("w:p"):
                continue
            ps = child.find(qn("w:pPr") + "/" + qn("w:pStyle"))
            sid = ps.get(qn("w:val")) if ps is not None else ""
            sname = style_names.get(sid, "")
            text = para_text(child).strip()

            if sname.startswith("Heading"):
                level = int(sname.split()[-1])
                anchor = find_anchor(text)
                if anchor is not None:
                    cursor = anchor
                    continue
                num = re.match(r"^(\d+(?:\.\d+)*)", text)
                depth = len(num.group(1).split(".")) if num else level
                target = {1: "1", 2: "21", 3: "31", 4: "4"}[depth]
                el = deepcopy(child)
                set_pstyle(el, target)
                insert(el)
                pending_caption = False
                continue
            if sname in ("Horizontal Rule", "TOC Heading"):
                continue

            blips = child.findall(".//" + A + "blip")
            if blips:
                pic_par = doc.add_paragraph()
                run = pic_par.add_run()
                blob = frag.part.related_parts[blips[0].get(R + "embed")].blob
                run.add_picture(BytesIO(blob), width=Inches(6.1))
                el = pic_par._p
                body.remove(el)
                insert(el)
                pending_caption = True
                continue

            el = deepcopy(child)
            numpr = el.find(qn("w:pPr") + "/" + qn("w:numPr"))
            if numpr is not None:
                numid = numpr.find(qn("w:numId")).get(qn("w:val"))
                ilvl = numpr.find(qn("w:ilvl"))
                ilvl = ilvl.get(qn("w:val")) if ilvl is not None else "0"
                fmt = num_fmt.get(numid, {}).get(ilvl, "bullet")
                set_pstyle(el, "a0" if fmt == "bullet" else "a")
                numpr.getparent().remove(numpr)
            elif sname in ("Source Code",):
                set_pstyle(el, None)
                monospace_runs(el, size=18)
            elif sname in ("Caption", "Image Caption") or (pending_caption and text):
                set_pstyle(el, "af7")
            else:
                set_pstyle(el, None)
            for r in el.findall(".//" + qn("w:r")):
                rs = r.find(qn("w:rPr") + "/" + qn("w:rStyle"))
                if rs is not None and rs.get(qn("w:val")) in ("VerbatimChar", "Verbatim Char"):
                    rs.getparent().remove(rs)
                    monospace_runs(r)
            insert(el)
            pending_caption = False

        doc.save(str(OUTLINE))
        print("saved", OUTLINE)


if __name__ == "__main__":
    main()
