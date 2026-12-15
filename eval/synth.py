"""Programmatic synthetic documents with KNOWN ground truth (no hand labelling).

dev and test use disjoint topic vocabularies and disjoint name lists, so a setting chosen on dev
cannot have memorised test words. Caveat: this measures the extractor on clean, templated layouts;
real documents are harder, so treat numbers as an optimistic ceiling, not field accuracy.
"""
from __future__ import annotations

import os
import random

import pymupdf
import docx

TOPICS = {
    "dev": [
        "graph neural network clustering embedding sparse kernel manifold regression latent tensor spectral",
        "soil nitrogen irrigation crop yield fertilizer drought rainfall wheat moisture sensor",
        "protein folding enzyme ligand binding peptide residue mutation assay receptor kinase",
        "turbine blade aerodynamic airfoil turbulence compressor thrust wake boundary vortex",
        "credit lending default borrower collateral interest bond liquidity volatility portfolio",
        "seismic fault tectonic magnitude aftershock epicenter subduction crust rupture basin",
    ],
    "test": [
        "ocean current salinity plankton coral reef tidal estuary sediment upwelling thermocline",
        "battery electrode lithium anode cathode electrolyte charging degradation cell capacity",
        "clinical trial cohort placebo dosage biomarker survival mortality relapse randomized",
        "compiler register bytecode parser syntax optimizer linker runtime memory allocation",
        "curriculum pedagogy literacy classroom assessment tutoring student engagement grading",
        "satellite orbit telemetry payload antenna thruster altitude launch reentry attitude",
    ],
}
FIRST = {"dev": ["Aria", "Bruno", "Chen", "Dara", "Elif", "Farid", "Gita", "Hugo", "Ines", "Jonas"],
         "test": ["Kavya", "Lars", "Mei", "Nadir", "Olga", "Pavel", "Quinn", "Rosa", "Sven", "Tariq"]}
LAST = {"dev": ["Abernathy", "Bianchi", "Castellanos", "Dvorak", "Eriksen", "Fontaine", "Grünewald", "Haddad"],
        "test": ["Iwasaki", "Jankowski", "Kowalczyk", "Lindqvist", "Mbeki", "Novak", "Okafor", "Petrov"]}
GENERIC = ("we study the problem of a method that shows results in this paper because the approach improves over "
           "previous work and provides an analysis of several cases while the data suggest a clear trend").split()
TITLE_FORMS = ["{a} {b} for {c} {d}", "Towards {a} {b}: A Study of {c}", "On the {a} of {b} and {c}", "{a} {b} {c}: Methods and Evidence"]
BYLINES = ["{names}", "By {names}", "Authors: {names}"]
MONTHS = ["March 2021", "June 2019", "November 2022", "January 2020"]


def make_doc(rng: random.Random, split: str) -> dict:
    words = rng.choice(TOPICS[split]).split()
    a, b, c, d = (w.capitalize() for w in rng.sample(words, 4))
    title = rng.choice(TITLE_FORMS).format(a=a, b=b, c=c, d=d)
    n_auth = rng.choice([0, 1, 1, 2, 3, 4])
    authors = []
    while len(authors) < n_auth:
        nm = f"{rng.choice(FIRST[split])} {rng.choice(LAST[split])}"
        if nm not in authors:
            authors.append(nm)
    kw_pool = rng.sample(words, 6)
    keywords = [f"{kw_pool[0]} {kw_pool[1]}", f"{kw_pool[2]} {kw_pool[3]}", f"{kw_pool[4]} {kw_pool[5]}"]
    def sentence() -> str:
        s = rng.sample(GENERIC, 8) + rng.sample(words, 2)
        if rng.random() < 0.5:
            s += rng.choice(keywords).split()
        rng.shuffle(s)
        return " ".join(s).capitalize() + "."
    n_par = rng.randint(4, 40)
    paras = [" ".join(sentence() for _ in range(rng.randint(3, 6))) for _ in range(n_par)]
    # every planted phrase appears verbatim several times (this is the labelling rule, stated openly)
    for kw in keywords:
        for _ in range(4):
            i = rng.randrange(len(paras))
            paras[i] += f" Notably the {kw} matters here."
    lines = [title]
    if authors:
        names = ", ".join(authors[:-1]) + (" and " if len(authors) > 1 else "") + authors[-1]
        lines.append(rng.choice(BYLINES).format(names=names))
    if rng.random() < 0.5:
        lines.append(rng.choice(MONTHS))
    lines.append("Abstract")
    return {"title": title, "authors": authors, "keywords": keywords, "head": lines, "paras": paras}


def true_text(d: dict) -> str:
    return "\n".join(d["head"] + d["paras"])


def write(d: dict, path: str) -> None:
    ext = os.path.splitext(path)[1]
    if ext == ".txt":
        open(path, "w", encoding="utf-8").write(true_text(d))
    elif ext == ".docx":
        doc = docx.Document()
        doc.add_paragraph(d["head"][0], style="Title") if False else doc.add_paragraph(d["head"][0])
        for l in d["head"][1:] + d["paras"]:
            doc.add_paragraph(l)
        doc.save(path)
    else:
        pdf = pymupdf.open()
        page = pdf.new_page(); y = 60
        rect = lambda y0: pymupdf.Rect(50, y0, 545, 790)
        page.insert_textbox(pymupdf.Rect(50, 40, 545, 100), d["head"][0], fontsize=20, fontname="helv")
        y = 110
        for l in d["head"][1:]:
            page.insert_text((50, y), l, fontsize=11); y += 18
        for p in d["paras"]:
            while True:
                n = page.insert_textbox(rect(y), p, fontsize=10)
                if n >= 0:
                    y = 790 - n + 6 if False else y + (len(p) / 95 + 1) * 13.5
                    break
                page = pdf.new_page(); y = 50
            if y > 770:
                page = pdf.new_page(); y = 50
        for i, pg in enumerate(pdf):
            pg.insert_text((290, 820), f"- {i + 1} -", fontsize=9)   # page-number footer (noise)
        pdf.save(path)
