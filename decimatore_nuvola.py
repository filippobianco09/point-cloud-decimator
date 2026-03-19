#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║        DECIMATORE NUVOLA DI PUNTI  –  GUI Desktop           ║
║        Input: .shp / .dxf   Output: .shp / .dxf             ║
║        Dipendenze: numpy, scipy  (stdlib: tkinter)           ║
╚══════════════════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import struct
import re
import math
import random as rnd
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


# ═══════════════════════════════════════════════════════════════
#  PALETTE & STILI
# ═══════════════════════════════════════════════════════════════

C = {
    "bg":        "#0f1117",
    "bg2":       "#181c27",
    "bg3":       "#1f2435",
    "border":    "#2a3050",
    "accent":    "#00c8ff",
    "accent2":   "#ff6b35",
    "green":     "#00e676",
    "yellow":    "#ffd740",
    "red":       "#ff5252",
    "text":      "#e8eaf6",
    "text2":     "#7986cb",
    "text3":     "#4a5280",
}

FONT_TITLE  = ("Courier New", 13, "bold")
FONT_LABEL  = ("Courier New", 9)
FONT_MONO   = ("Courier New", 8)
FONT_BIG    = ("Courier New", 22, "bold")
FONT_BTN    = ("Courier New", 9, "bold")


# ═══════════════════════════════════════════════════════════════
#  LETTURA  .SHP
# ═══════════════════════════════════════════════════════════════

def leggi_shp(percorso: str) -> np.ndarray:
    percorso = Path(percorso)
    punti = []
    with open(percorso, "rb") as f:
        f.read(24); f.read(4); f.read(4)
        shape_type = struct.unpack("<i", f.read(4))[0]
        f.read(64)
        if shape_type not in {1, 11, 18, 21}:
            raise ValueError(f"Tipo SHP {shape_type} non supportato (attesi: 1, 11, 18, 21).")
        while True:
            header = f.read(8)
            if len(header) < 8: break
            content_len = struct.unpack(">i", header[4:8])[0] * 2
            contenuto = f.read(content_len)
            if len(contenuto) < 4: break
            rec_type = struct.unpack("<i", contenuto[:4])[0]
            if rec_type == 0: continue
            elif rec_type in (1, 21):
                if content_len < 20: continue
                x, y = struct.unpack("<dd", contenuto[4:20])
                z = struct.unpack("<d", contenuto[20:28])[0] if rec_type == 21 and content_len >= 28 else 0.0
                punti.append((x, y, z))
            elif rec_type == 11:
                if content_len < 28: continue
                x, y, z = struct.unpack("<ddd", contenuto[4:28])
                punti.append((x, y, z))
            elif rec_type == 18:
                if content_len < 44: continue
                num_pts = struct.unpack("<i", contenuto[36:40])[0]
                offset = 40; xy_size = num_pts * 16
                if content_len < offset + xy_size: continue
                xy_flat = struct.unpack(f"<{num_pts*2}d", contenuto[offset:offset+xy_size])
                xs = xy_flat[0::2]; ys = xy_flat[1::2]
                z_start = offset + xy_size + 16; z_size = num_pts * 8
                zs = struct.unpack(f"<{num_pts}d", contenuto[z_start:z_start+z_size]) \
                     if content_len >= z_start + z_size else [0.0]*num_pts
                for x, y, z in zip(xs, ys, zs):
                    punti.append((x, y, z))
    if not punti:
        raise ValueError("Nessun punto trovato nel file .shp.")
    return np.array(punti, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  LETTURA  .DXF
# ═══════════════════════════════════════════════════════════════

def leggi_dxf(percorso: str) -> np.ndarray:
    """Legge entità POINT (e INSERT opzionali) da un DXF ASCII."""
    percorso = Path(percorso)
    punti = []

    with open(percorso, "r", encoding="utf-8", errors="replace") as f:
        righe = [r.rstrip() for r in f]

    i = 0
    n = len(righe)
    in_entities = False

    while i < n - 1:
        codice = righe[i].strip()
        valore = righe[i + 1].strip() if i + 1 < n else ""

        if codice == "2" and valore == "ENTITIES":
            in_entities = True
        elif codice == "2" and valore in ("BLOCKS", "OBJECTS", "TABLES", "HEADER", "CLASSES"):
            in_entities = False

        if in_entities and codice == "0" and valore == "POINT":
            # Leggi coordinate del punto
            x = y = z = 0.0
            j = i + 2
            while j < n - 1 and not (righe[j].strip() == "0"):
                c = righe[j].strip()
                v = righe[j + 1].strip()
                try:
                    if   c == "10": x = float(v)
                    elif c == "20": y = float(v)
                    elif c == "30": z = float(v)
                except ValueError:
                    pass
                j += 2
            punti.append((x, y, z))
            i = j
            continue

        i += 2

    if not punti:
        raise ValueError("Nessun POINT trovato nel file .dxf.\n"
                         "Assicurati che il file contenga entità POINT nella sezione ENTITIES.")
    return np.array(punti, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
#  SCRITTURA  .SHP
# ═══════════════════════════════════════════════════════════════

def scrivi_shp(percorso: str, punti: np.ndarray):
    percorso = Path(percorso)
    n = len(punti)
    CONTENT_LEN_WORDS = 18
    REC_BYTES = 8 + CONTENT_LEN_WORDS * 2
    shp_len_words = (100 + n * REC_BYTES) // 2
    bbox_xmin, bbox_ymin = punti[:, 0].min(), punti[:, 1].min()
    bbox_xmax, bbox_ymax = punti[:, 0].max(), punti[:, 1].max()
    zmin, zmax = punti[:, 2].min(), punti[:, 2].max()

    def shp_header(file_len_words):
        h  = struct.pack(">i", 9994)
        h += b"\x00" * 20
        h += struct.pack(">i", file_len_words)
        h += struct.pack("<i", 1000)
        h += struct.pack("<i", 11)
        h += struct.pack("<8d", bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax, zmin, zmax, 0.0, 0.0)
        return h

    with open(percorso.with_suffix(".shp"), "wb") as shp_f, \
         open(percorso.with_suffix(".shx"), "wb") as shx_f:
        shp_f.write(shp_header(shp_len_words))
        shx_f.write(shp_header((100 + n * 8) // 2))
        offset_words = 50
        for i, (x, y, z) in enumerate(punti):
            rec_header  = struct.pack(">ii", i + 1, CONTENT_LEN_WORDS)
            rec_content = struct.pack("<idddd", 11, x, y, z, 0.0)
            shp_f.write(rec_header + rec_content)
            shx_f.write(struct.pack(">ii", offset_words, CONTENT_LEN_WORDS))
            offset_words += 4 + CONTENT_LEN_WORDS

    with open(percorso.with_suffix(".dbf"), "wb") as dbf_f:
        header_size = 32 + 32 + 1; record_size = 11
        dbf_f.write(struct.pack("<B", 3)); dbf_f.write(struct.pack("<3B", 26, 3, 18))
        dbf_f.write(struct.pack("<I", n)); dbf_f.write(struct.pack("<H", header_size))
        dbf_f.write(struct.pack("<H", record_size)); dbf_f.write(b"\x00" * 20)
        dbf_f.write(b"ID\x00\x00\x00\x00\x00\x00\x00\x00\x00"); dbf_f.write(b"N")
        dbf_f.write(b"\x00" * 4); dbf_f.write(struct.pack("<BB", 10, 0))
        dbf_f.write(b"\x00" * 14); dbf_f.write(b"\x0D")
        for i in range(n): dbf_f.write(b" " + f"{i+1:10d}".encode("ascii"))
        dbf_f.write(b"\x1A")


# ═══════════════════════════════════════════════════════════════
#  SCRITTURA  .DXF  (R2010 / AC1024 – ZWCAD compatibile)
# ═══════════════════════════════════════════════════════════════

def scrivi_dxf(percorso: str, punti: np.ndarray, layer: str = "PUNTI_NUVOLA"):
    percorso = Path(percorso)
    n = len(punti)
    xmin, ymin, zmin = punti.min(axis=0)
    xmax, ymax, zmax = punti.max(axis=0)
    cx = (xmin + xmax) / 2;  cy = (ymin + ymax) / 2
    height = max(ymax - ymin, xmax - xmin, 1.0)
    HANDLE_ENT_BASE = 0x100

    out = []
    def grp(code, value): out.append(f"{code:>3}\n{value}")

    grp(0,"SECTION"); grp(2,"HEADER")
    grp(9,"$ACADVER"); grp(1,"AC1024")
    grp(9,"$ACADMAINTVER"); grp(70,"6")
    grp(9,"$DWGCODEPAGE"); grp(3,"ANSI_1252")
    grp(9,"$INSBASE"); grp(10,"0.0"); grp(20,"0.0"); grp(30,"0.0")
    grp(9,"$EXTMIN"); grp(10,f"{xmin:.8g}"); grp(20,f"{ymin:.8g}"); grp(30,f"{zmin:.8g}")
    grp(9,"$EXTMAX"); grp(10,f"{xmax:.8g}"); grp(20,f"{ymax:.8g}"); grp(30,f"{zmax:.8g}")
    grp(9,"$LIMMIN"); grp(10,f"{xmin:.8g}"); grp(20,f"{ymin:.8g}")
    grp(9,"$LIMMAX"); grp(10,f"{xmax:.8g}"); grp(20,f"{ymax:.8g}")
    grp(9,"$LTSCALE"); grp(40,"1.0")
    grp(9,"$CLAYER"); grp(8,layer)
    grp(9,"$CELTYPE"); grp(6,"ByLayer")
    grp(9,"$CECOLOR"); grp(62,"256")
    grp(9,"$CELTSCALE"); grp(40,"1.0")
    grp(9,"$LUNITS"); grp(70,"2")
    grp(9,"$LUPREC"); grp(70,"4")
    grp(9,"$AUNITS"); grp(70,"0")
    grp(9,"$AUPREC"); grp(70,"0")
    grp(9,"$PDMODE"); grp(70,"35")
    grp(9,"$PDSIZE"); grp(40,"0.0")
    grp(9,"$HANDSEED"); grp(5,"FFFF")
    grp(9,"$MEASUREMENT"); grp(70,"1")
    grp(9,"$INSUNITS"); grp(70,"6")
    grp(9,"$TILEMODE"); grp(70,"1")
    grp(9,"$PSTYLEMODE"); grp(290,"1")
    grp(9,"$CELWEIGHT"); grp(370,"-1")
    grp(9,"$LWDISPLAY"); grp(290,"0")
    grp(9,"$FINGERPRINTGUID"); grp(2,"{00000000-0000-0000-0000-000000000000}")
    grp(9,"$VERSIONGUID"); grp(2,"{00000000-0000-0000-0000-000000000000}")
    grp(0,"ENDSEC")

    grp(0,"SECTION"); grp(2,"CLASSES"); grp(0,"ENDSEC")

    grp(0,"SECTION"); grp(2,"TABLES")
    # VPORT
    grp(0,"TABLE"); grp(2,"VPORT"); grp(5,"7"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"1")
    grp(0,"VPORT"); grp(5,"17"); grp(330,"7")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbViewportTableRecord")
    grp(2,"*Active"); grp(70,"0")
    grp(10,f"{cx:.8g}"); grp(20,f"{cy:.8g}")
    grp(11,"1.0"); grp(21,"1.0")
    grp(12,f"{cx:.8g}"); grp(22,f"{cy:.8g}")
    grp(13,"0.0"); grp(23,"0.0"); grp(14,"10.0"); grp(24,"10.0")
    grp(15,"10.0"); grp(25,"10.0")
    grp(16,"0.0"); grp(26,"0.0"); grp(36,"1.0")
    grp(17,"0.0"); grp(27,"0.0"); grp(37,"0.0")
    grp(40,f"{height:.8g}"); grp(41,"1.0"); grp(42,"50.0"); grp(43,"0.0"); grp(44,"0.0")
    grp(50,"0.0"); grp(51,"0.0"); grp(71,"0"); grp(72,"100")
    grp(73,"1"); grp(74,"3"); grp(75,"0"); grp(76,"0"); grp(77,"0"); grp(78,"0")
    grp(0,"ENDTAB")
    # LTYPE
    grp(0,"TABLE"); grp(2,"LTYPE"); grp(5,"4"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"3")
    for nm,hh in (("ByBlock","18"),("ByLayer","19"),("Continuous","14")):
        grp(0,"LTYPE"); grp(5,hh); grp(330,"4")
        grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbLinetypeTableRecord")
        grp(2,nm); grp(70,"0"); grp(3,"" if nm!="Continuous" else "Solid line")
        grp(72,"65"); grp(73,"0"); grp(40,"0.0")
    grp(0,"ENDTAB")
    # LAYER
    grp(0,"TABLE"); grp(2,"LAYER"); grp(5,"2"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"2")
    grp(0,"LAYER"); grp(5,"12"); grp(330,"2")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbLayerTableRecord")
    grp(2,"0"); grp(70,"0"); grp(62,"7"); grp(6,"Continuous"); grp(370,"-3"); grp(390,"0"); grp(348,"0")
    grp(0,"LAYER"); grp(5,"13"); grp(330,"2")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbLayerTableRecord")
    grp(2,layer); grp(70,"0"); grp(62,"3"); grp(6,"Continuous"); grp(370,"-3"); grp(390,"0"); grp(348,"0")
    grp(0,"ENDTAB")
    # STYLE
    grp(0,"TABLE"); grp(2,"STYLE"); grp(5,"3"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"1")
    grp(0,"STYLE"); grp(5,"15"); grp(330,"3")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbTextStyleTableRecord")
    grp(2,"Standard"); grp(70,"0"); grp(40,"0.0"); grp(41,"1.0")
    grp(50,"0.0"); grp(71,"0"); grp(42,"2.5"); grp(4,"txt"); grp(1,"")
    grp(0,"ENDTAB")
    # VIEW
    grp(0,"TABLE"); grp(2,"VIEW"); grp(5,"5"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"0"); grp(0,"ENDTAB")
    # UCS
    grp(0,"TABLE"); grp(2,"UCS"); grp(5,"6"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"0"); grp(0,"ENDTAB")
    # APPID
    grp(0,"TABLE"); grp(2,"APPID"); grp(5,"8"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"1")
    grp(0,"APPID"); grp(5,"16"); grp(330,"8")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbRegAppTableRecord")
    grp(2,"ACAD"); grp(70,"0"); grp(0,"ENDTAB")
    # DIMSTYLE
    grp(0,"TABLE"); grp(2,"DIMSTYLE"); grp(5,"9"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"1")
    grp(0,"DIMSTYLE"); grp(105,"1A"); grp(330,"9")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbDimStyleTableRecord")
    grp(2,"Standard"); grp(70,"0"); grp(40,"1.0"); grp(41,"2.5"); grp(42,"0.625")
    grp(43,"3.75"); grp(44,"1.25"); grp(140,"2.5"); grp(141,"2.5"); grp(143,"0.03937007874")
    grp(144,"1.0"); grp(146,"1.0"); grp(147,"0.09375"); grp(171,"3"); grp(172,"1")
    grp(271,"4"); grp(272,"4"); grp(273,"2"); grp(274,"2"); grp(277,"2"); grp(278,"46")
    grp(283,"1"); grp(289,"3"); grp(340,"15"); grp(341,"0"); grp(371,"-2")
    grp(0,"ENDTAB")
    # BLOCK_RECORD
    grp(0,"TABLE"); grp(2,"BLOCK_RECORD"); grp(5,"1"); grp(330,"0")
    grp(100,"AcDbSymbolTable"); grp(70,"2")
    grp(0,"BLOCK_RECORD"); grp(5,"A"); grp(330,"1")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbBlockTableRecord")
    grp(2,"*Model_Space"); grp(340,"0")
    grp(0,"BLOCK_RECORD"); grp(5,"B"); grp(330,"1")
    grp(100,"AcDbSymbolTableRecord"); grp(100,"AcDbBlockTableRecord")
    grp(2,"*Paper_Space"); grp(340,"0")
    grp(0,"ENDTAB")
    grp(0,"ENDSEC")

    grp(0,"SECTION"); grp(2,"BLOCKS")
    for bname,bh,eh in (("*Model_Space","E","F"),("*Paper_Space","10","11")):
        grp(0,"BLOCK"); grp(5,bh); grp(330,"A" if "Model" in bname else "B")
        grp(100,"AcDbEntity"); grp(8,"0"); grp(100,"AcDbBlockBegin")
        grp(2,bname); grp(70,"0"); grp(10,"0.0"); grp(20,"0.0"); grp(30,"0.0")
        grp(3,bname); grp(1,"")
        grp(0,"ENDBLK"); grp(5,eh); grp(330,"A" if "Model" in bname else "B")
        grp(100,"AcDbEntity"); grp(8,"0"); grp(100,"AcDbBlockEnd")
    grp(0,"ENDSEC")

    grp(0,"SECTION"); grp(2,"ENTITIES")
    for i, (x, y, z) in enumerate(punti):
        h = format(HANDLE_ENT_BASE + i, "X")
        grp(0,"POINT"); grp(5,h); grp(330,"A")
        grp(100,"AcDbEntity"); grp(8,layer)
        grp(100,"AcDbPoint")
        grp(10,f"{x:.8g}"); grp(20,f"{y:.8g}"); grp(30,f"{z:.8g}")
        grp(50,"0.0")
    grp(0,"ENDSEC")

    grp(0,"SECTION"); grp(2,"OBJECTS")
    grp(0,"DICTIONARY"); grp(5,"C"); grp(330,"0")
    grp(100,"AcDbDictionary"); grp(281,"1")
    grp(3,"ACAD_GROUP"); grp(350,"D")
    grp(3,"ACAD_MLINESTYLE"); grp(350,"1B")
    grp(0,"DICTIONARY"); grp(5,"D"); grp(330,"C")
    grp(100,"AcDbDictionary"); grp(281,"1")
    grp(0,"DICTIONARY"); grp(5,"1B"); grp(330,"C")
    grp(100,"AcDbDictionary"); grp(281,"1")
    grp(3,"Standard"); grp(350,"1C")
    grp(0,"MLINESTYLE"); grp(5,"1C"); grp(330,"1B")
    grp(100,"AcDbMlineStyle"); grp(2,"Standard"); grp(70,"0"); grp(3,"")
    grp(62,"256"); grp(51,"90.0"); grp(52,"90.0"); grp(71,"2")
    grp(49,"0.5"); grp(62,"256"); grp(6,"")
    grp(49,"-0.5"); grp(62,"256"); grp(6,"")
    grp(0,"ENDSEC")
    grp(0,"EOF")

    with open(percorso, "w", encoding="ascii", errors="replace", newline="\r\n") as f:
        f.write("\n".join(out) + "\n")


# ═══════════════════════════════════════════════════════════════
#  ALGORITMI DI DECIMAZIONE
# ═══════════════════════════════════════════════════════════════

def decima_voxel(punti, raggio, modo="piu_vicino", progress_cb=None):
    minimo = punti.min(axis=0)
    idx_voxel = np.floor((punti - minimo) / raggio).astype(np.int64)
    max_idx = idx_voxel.max(axis=0) + 1
    chiavi = (idx_voxel[:,0]*max_idx[1]*max_idx[2]
              + idx_voxel[:,1]*max_idx[2]
              + idx_voxel[:,2])
    ordine = np.argsort(chiavi, kind="stable")
    chiavi_ord = chiavi[ordine]
    punti_ord  = punti[ordine]
    splits = np.where(np.diff(chiavi_ord))[0] + 1
    gruppi = np.split(np.arange(len(punti_ord)), splits)
    risultato = []
    tot = len(gruppi)
    for idx, g in enumerate(gruppi):
        chunk = punti_ord[g]
        if modo == "centroide":
            risultato.append(chunk.mean(axis=0))
        else:
            centro = chunk.mean(axis=0)
            dist2 = ((chunk - centro)**2).sum(axis=1)
            risultato.append(chunk[dist2.argmin()])
        if progress_cb and idx % max(1, tot//100) == 0:
            progress_cb(int(idx/tot*100))
    return np.array(risultato, dtype=np.float64)


def decima_mindist(punti, raggio, progress_cb=None):
    tenuti = [punti[0]]
    tree = cKDTree([punti[0]])
    BATCH = 500
    n = len(punti)
    for i in range(1, n):
        if len(tree.query_ball_point(punti[i], r=raggio)) == 0:
            tenuti.append(punti[i])
            if len(tenuti) % BATCH == 0:
                tree = cKDTree(tenuti)
        if progress_cb and i % max(1, n//100) == 0:
            progress_cb(int(i/n*100))
    return np.array(tenuti, dtype=np.float64)


def decima_random(punti, percentuale, progress_cb=None):
    n = len(punti)
    k = max(1, int(round(n * percentuale / 100.0)))
    indici = sorted(rnd.sample(range(n), k))
    if progress_cb: progress_cb(100)
    return punti[indici]


# ═══════════════════════════════════════════════════════════════
#  ANTEPRIMA CANVAS 2D
# ═══════════════════════════════════════════════════════════════

def render_preview(canvas, punti, colore, titolo, label_widget):
    """Disegna la proiezione XY della nuvola su un Canvas tkinter."""
    canvas.delete("all")
    W = int(canvas["width"])
    H = int(canvas["height"])

    # sfondo
    canvas.create_rectangle(0, 0, W, H, fill=C["bg2"], outline=C["border"])

    if punti is None or len(punti) == 0:
        canvas.create_text(W//2, H//2, text="Nessun dato",
                           fill=C["text3"], font=FONT_MONO)
        label_widget.config(text=titolo)
        return

    # proiezione XY con margine
    margin = 18
    xs = punti[:, 0];  ys = punti[:, 1]
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    dx = xmax - xmin or 1.0
    dy = ymax - ymin or 1.0
    scale = min((W - 2*margin)/dx, (H - 2*margin)/dy)

    # Campiona max 8000 punti per velocità di rendering
    MAX_RENDER = 8000
    if len(punti) > MAX_RENDER:
        idx = np.random.choice(len(punti), MAX_RENDER, replace=False)
        campione = punti[idx]
    else:
        campione = punti

    # Disegna punti come pixel
    for x, y, _ in campione:
        px = int(margin + (x - xmin) * scale)
        py = int(H - margin - (y - ymin) * scale)
        canvas.create_rectangle(px, py, px+1, py+1, fill=colore, outline="")

    # Griglia leggera
    canvas.create_rectangle(margin, margin, W-margin, H-margin,
                             outline=C["border"], fill="")

    label_widget.config(text=f"{titolo}  [{len(punti):,} pt]")


# ═══════════════════════════════════════════════════════════════
#  APPLICAZIONE PRINCIPALE
# ═══════════════════════════════════════════════════════════════

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DECIMATORE NUVOLA DI PUNTI")
        self.configure(bg=C["bg"])
        self.resizable(True, True)
        self.minsize(900, 660)

        # Stato
        self.punti_originali  = None
        self.punti_decimati   = None
        self.file_input_path  = tk.StringVar(value="")
        self.algo_var         = tk.StringVar(value="voxel")
        self.raggio_var       = tk.StringVar(value="0.030")
        self.modo_voxel_var   = tk.StringVar(value="piu_vicino")
        self.percentuale_var  = tk.StringVar(value="50")
        self.output_fmt_var   = tk.StringVar(value="dxf")
        self.layer_var        = tk.StringVar(value="PUNTI_NUVOLA")
        self.progress_var     = tk.IntVar(value=0)
        self._worker          = None

        self._build_ui()
        self._update_algo_widgets()

    # ─── BUILD UI ────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ──────────────────────────────────────────
        header = tk.Frame(self, bg=C["bg"], pady=10)
        header.pack(fill="x", padx=20)

        tk.Label(header, text="◈  DECIMATORE", font=FONT_BIG,
                 bg=C["bg"], fg=C["accent"]).pack(side="left")
        tk.Label(header, text="  NUVOLA DI PUNTI  //  v2.0",
                 font=("Courier New", 11), bg=C["bg"], fg=C["text2"]).pack(side="left", pady=6)

        sep = tk.Frame(self, bg=C["border"], height=1)
        sep.pack(fill="x", padx=20)

        # ── Body ─────────────────────────────────────────────
        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=20, pady=10)

        # Colonna sinistra: controlli
        left = tk.Frame(body, bg=C["bg"], width=300)
        left.pack(side="left", fill="y", padx=(0, 12))
        left.pack_propagate(False)

        # Colonna destra: preview + log
        right = tk.Frame(body, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True)

        self._build_controls(left)
        self._build_preview(right)
        self._build_log(right)

        # ── Status bar ───────────────────────────────────────
        self._build_statusbar()

    def _section_label(self, parent, text):
        f = tk.Frame(parent, bg=C["bg"])
        f.pack(fill="x", pady=(14, 4))
        tk.Label(f, text=f"▸ {text}", font=FONT_LABEL,
                 bg=C["bg"], fg=C["accent"]).pack(side="left")
        tk.Frame(f, bg=C["border"], height=1).pack(side="left", fill="x", expand=True, padx=8)

    def _build_controls(self, parent):
        # ── INPUT ────────────────────────────────────────────
        self._section_label(parent, "INPUT")

        inp_frame = tk.Frame(parent, bg=C["bg3"], relief="flat",
                             highlightbackground=C["border"], highlightthickness=1)
        inp_frame.pack(fill="x", pady=2)

        tk.Label(inp_frame, textvariable=self.file_input_path,
                 bg=C["bg3"], fg=C["text"], font=FONT_MONO,
                 anchor="w", wraplength=220).pack(side="left", padx=8, pady=6, fill="x", expand=True)

        self._btn(inp_frame, "SFOGLIA", self._scegli_file,
                  color=C["accent"]).pack(side="right", padx=6, pady=6)

        # info punti originali
        self.lbl_orig_info = tk.Label(parent, text="—",
                                       bg=C["bg"], fg=C["text2"], font=FONT_MONO, anchor="w")
        self.lbl_orig_info.pack(fill="x", padx=2)

        # ── ALGORITMO ────────────────────────────────────────
        self._section_label(parent, "ALGORITMO")

        algos = [
            ("Voxel Grid   (veloce)",   "voxel"),
            ("Min-Distance (preciso)",  "mindist"),
            ("Random       (casuale)",  "random"),
        ]
        for txt, val in algos:
            rb = tk.Radiobutton(parent, text=txt, variable=self.algo_var, value=val,
                                bg=C["bg"], fg=C["text"], font=FONT_MONO,
                                selectcolor=C["bg3"], activebackground=C["bg"],
                                activeforeground=C["accent"],
                                command=self._update_algo_widgets)
            rb.pack(anchor="w", padx=4)

        # Parametri dinamici
        self.frame_raggio = tk.Frame(parent, bg=C["bg"])
        self.frame_raggio.pack(fill="x", pady=2)
        tk.Label(self.frame_raggio, text="Raggio (m):", bg=C["bg"],
                 fg=C["text2"], font=FONT_MONO).pack(side="left")
        self.entry_raggio = tk.Entry(self.frame_raggio, textvariable=self.raggio_var,
                                      bg=C["bg3"], fg=C["accent"], font=FONT_MONO,
                                      insertbackground=C["accent"],
                                      relief="flat", width=10,
                                      highlightbackground=C["border"], highlightthickness=1)
        self.entry_raggio.pack(side="left", padx=6)

        self.frame_modo = tk.Frame(parent, bg=C["bg"])
        self.frame_modo.pack(fill="x", pady=2)
        tk.Label(self.frame_modo, text="Modo cella:", bg=C["bg"],
                 fg=C["text2"], font=FONT_MONO).pack(side="left")
        for txt, val in (("più vicino", "piu_vicino"), ("centroide", "centroide")):
            tk.Radiobutton(self.frame_modo, text=txt, variable=self.modo_voxel_var,
                           value=val, bg=C["bg"], fg=C["text"], font=FONT_MONO,
                           selectcolor=C["bg3"], activebackground=C["bg"],
                           activeforeground=C["accent"]).pack(side="left", padx=4)

        self.frame_perc = tk.Frame(parent, bg=C["bg"])
        self.frame_perc.pack(fill="x", pady=2)
        tk.Label(self.frame_perc, text="Mantieni %:", bg=C["bg"],
                 fg=C["text2"], font=FONT_MONO).pack(side="left")
        self.entry_perc = tk.Entry(self.frame_perc, textvariable=self.percentuale_var,
                                    bg=C["bg3"], fg=C["accent"], font=FONT_MONO,
                                    insertbackground=C["accent"],
                                    relief="flat", width=8,
                                    highlightbackground=C["border"], highlightthickness=1)
        self.entry_perc.pack(side="left", padx=6)

        # ── OUTPUT ───────────────────────────────────────────
        self._section_label(parent, "OUTPUT")

        fmt_frame = tk.Frame(parent, bg=C["bg"])
        fmt_frame.pack(fill="x", pady=2)
        tk.Label(fmt_frame, text="Formato:", bg=C["bg"],
                 fg=C["text2"], font=FONT_MONO).pack(side="left")
        for txt, val in (("DXF", "dxf"), ("SHP", "shp")):
            tk.Radiobutton(fmt_frame, text=txt, variable=self.output_fmt_var,
                           value=val, bg=C["bg"], fg=C["text"], font=FONT_MONO,
                           selectcolor=C["bg3"], activebackground=C["bg"],
                           activeforeground=C["accent"]).pack(side="left", padx=6)

        lay_frame = tk.Frame(parent, bg=C["bg"])
        lay_frame.pack(fill="x", pady=2)
        tk.Label(lay_frame, text="Layer DXF:", bg=C["bg"],
                 fg=C["text2"], font=FONT_MONO).pack(side="left")
        tk.Entry(lay_frame, textvariable=self.layer_var,
                 bg=C["bg3"], fg=C["accent"], font=FONT_MONO,
                 insertbackground=C["accent"], relief="flat", width=16,
                 highlightbackground=C["border"], highlightthickness=1).pack(side="left", padx=6)

        # ── AZIONI ───────────────────────────────────────────
        self._section_label(parent, "AZIONI")

        self.btn_decima = self._btn(parent, "▶  DECIMA", self._avvia_decimazione,
                                     color=C["green"], big=True)
        self.btn_decima.pack(fill="x", pady=4)

        self.btn_salva = self._btn(parent, "↓  SALVA OUTPUT", self._salva_output,
                                    color=C["yellow"])
        self.btn_salva.pack(fill="x", pady=2)
        self.btn_salva.winfo_children()[0].config(state="disabled", fg=C["text3"])
        self.btn_salva.config(bg=C["text3"])

        # ── STATISTICHE ──────────────────────────────────────
        self._section_label(parent, "STATISTICHE")

        self.stats_frame = tk.Frame(parent, bg=C["bg3"],
                                     highlightbackground=C["border"], highlightthickness=1)
        self.stats_frame.pack(fill="x", pady=2)
        self.lbl_stats = tk.Label(self.stats_frame,
                                   text="Carica un file per iniziare.",
                                   bg=C["bg3"], fg=C["text2"], font=FONT_MONO,
                                   justify="left", anchor="w", padx=8, pady=6)
        self.lbl_stats.pack(fill="x")

    def _build_preview(self, parent):
        prev_row = tk.Frame(parent, bg=C["bg"])
        prev_row.pack(fill="both", expand=True)

        for lbl_txt, attr_canvas, attr_label, col in (
            ("ORIGINALE",  "_canvas_orig",  "_lbl_orig",  C["accent"]),
            ("DECIMATA",   "_canvas_dec",   "_lbl_dec",   C["green"]),
        ):
            box = tk.Frame(prev_row, bg=C["bg"])
            box.pack(side="left", fill="both", expand=True, padx=4)

            lbl = tk.Label(box, text=lbl_txt, bg=C["bg"],
                           fg=col, font=FONT_LABEL)
            lbl.pack(anchor="w")
            setattr(self, attr_label, lbl)

            c = tk.Canvas(box, bg=C["bg2"], width=340, height=240,
                          highlightbackground=C["border"], highlightthickness=1)
            c.pack(fill="both", expand=True)
            setattr(self, attr_canvas, c)

    def _build_log(self, parent):
        log_frame = tk.Frame(parent, bg=C["bg"])
        log_frame.pack(fill="x", pady=(6, 0))

        tk.Label(log_frame, text="▸ LOG", font=FONT_LABEL,
                 bg=C["bg"], fg=C["text2"]).pack(anchor="w")

        self.log_text = tk.Text(log_frame, height=5, bg=C["bg2"],
                                 fg=C["text2"], font=FONT_MONO,
                                 relief="flat", state="disabled",
                                 highlightbackground=C["border"], highlightthickness=1)
        self.log_text.pack(fill="x")
        self.log_text.tag_config("ok",   foreground=C["green"])
        self.log_text.tag_config("err",  foreground=C["red"])
        self.log_text.tag_config("warn", foreground=C["yellow"])
        self.log_text.tag_config("info", foreground=C["accent"])

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=C["bg3"], height=28,
                       highlightbackground=C["border"], highlightthickness=1)
        bar.pack(fill="x", side="bottom")

        self.progress = ttk.Progressbar(bar, variable=self.progress_var,
                                         maximum=100, length=200,
                                         style="Accent.Horizontal.TProgressbar")
        self.progress.pack(side="left", padx=10, pady=5)

        self.lbl_status = tk.Label(bar, text="Pronto.", bg=C["bg3"],
                                    fg=C["text2"], font=FONT_MONO)
        self.lbl_status.pack(side="left", padx=6)

        # Stile progressbar
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Accent.Horizontal.TProgressbar",
                         troughcolor=C["bg"], background=C["accent"],
                         darkcolor=C["accent"], lightcolor=C["accent"],
                         bordercolor=C["border"], thickness=14)

    # ─── WIDGET HELPER ───────────────────────────────────────

    def _btn(self, parent, text, cmd, color=C["text"], big=False):
        f = tk.Frame(parent, bg=color, padx=1, pady=1)
        b = tk.Button(f, text=text, command=cmd,
                      bg=C["bg3"], fg=color,
                      font=FONT_BTN if not big else ("Courier New", 10, "bold"),
                      relief="flat", cursor="hand2",
                      activebackground=color, activeforeground=C["bg"],
                      padx=10, pady=6 if big else 4)
        b.pack(fill="both")
        b._frame = f
        return f

    # ─── ALGO WIDGET TOGGLE ──────────────────────────────────

    def _update_algo_widgets(self):
        algo = self.algo_var.get()
        for w in (self.frame_raggio, self.frame_modo):
            for c in w.winfo_children():
                c.config(state="normal" if algo in ("voxel","mindist") else "disabled")
        self.frame_modo.pack() if algo == "voxel" else self.frame_modo.pack_forget()
        for c in self.frame_perc.winfo_children():
            c.config(state="normal" if algo == "random" else "disabled")

    # ─── SCEGLI FILE ─────────────────────────────────────────

    def _scegli_file(self):
        path = filedialog.askopenfilename(
            title="Seleziona file di input",
            filetypes=[("Shapefile / DXF", "*.shp *.dxf"),
                       ("Shapefile", "*.shp"),
                       ("DXF", "*.dxf"),
                       ("Tutti i file", "*.*")]
        )
        if not path:
            return
        self.file_input_path.set(Path(path).name)
        self._input_path = path
        self._carica_file(path)

    def _carica_file(self, path):
        def _task():
            try:
                self._log(f"Caricamento: {Path(path).name}", "info")
                self._status("Lettura file…")
                ext = Path(path).suffix.lower()
                if ext == ".shp":
                    punti = leggi_shp(path)
                elif ext == ".dxf":
                    punti = leggi_dxf(path)
                else:
                    raise ValueError(f"Formato non supportato: {ext}")
                self.punti_originali = punti
                self.punti_decimati  = None
                self.after(0, self._dopo_caricamento)
            except Exception as e:
                self.after(0, lambda: self._log(f"ERRORE: {e}", "err"))
                self.after(0, lambda: self._status("Errore nel caricamento."))
        threading.Thread(target=_task, daemon=True).start()

    def _dopo_caricamento(self):
        p = self.punti_originali
        n = len(p)
        xmin,ymin,zmin = p.min(axis=0); xmax,ymax,zmax = p.max(axis=0)
        self._log(f"Caricati {n:,} punti  ✓", "ok")
        self.lbl_orig_info.config(text=f"{n:,} punti")
        self._aggiorna_stats()
        self._status(f"{n:,} punti caricati.")
        render_preview(self._canvas_orig, p, C["accent"],
                       "ORIGINALE", self._lbl_orig)
        render_preview(self._canvas_dec, None, C["green"],
                       "DECIMATA", self._lbl_dec)
        self.btn_salva.winfo_children()[0].config(state="disabled", fg=C["text3"])
        self.btn_salva.config(bg=C["text3"])

    # ─── DECIMAZIONE ─────────────────────────────────────────

    def _avvia_decimazione(self):
        if self.punti_originali is None:
            messagebox.showwarning("Nessun file", "Carica prima un file .shp o .dxf.")
            return
        if self._worker and self._worker.is_alive():
            return

        self.btn_decima.winfo_children()[0].config(state="disabled")
        self.progress_var.set(0)
        self._worker = threading.Thread(target=self._task_decima, daemon=True)
        self._worker.start()

    def _task_decima(self):
        try:
            algo = self.algo_var.get()
            self._status("Decimazione in corso…")

            def cb(v):
                self.after(0, lambda: self.progress_var.set(v))
                self.after(0, lambda: self._status(f"Decimazione… {v}%"))

            if algo == "voxel":
                r = float(self.raggio_var.get())
                modo = self.modo_voxel_var.get()
                self._log(f"Voxel Grid  raggio={r}  modo={modo}", "info")
                result = decima_voxel(self.punti_originali, r, modo, cb)

            elif algo == "mindist":
                r = float(self.raggio_var.get())
                self._log(f"Min-Distance  raggio={r}", "info")
                result = decima_mindist(self.punti_originali, r, cb)

            else:
                pct = float(self.percentuale_var.get())
                self._log(f"Random  {pct:.1f}%", "info")
                result = decima_random(self.punti_originali, pct, cb)

            self.punti_decimati = result
            self.after(0, self._dopo_decimazione)

        except Exception as e:
            self.after(0, lambda: self._log(f"ERRORE decimazione: {e}", "err"))
            self.after(0, lambda: self._status("Errore."))
            self.after(0, lambda: self.btn_decima.winfo_children()[0].config(state="normal"))

    def _dopo_decimazione(self):
        orig = len(self.punti_originali)
        dec  = len(self.punti_decimati)
        rid  = (1 - dec/orig) * 100
        self._log(f"Decimazione completata  {orig:,} → {dec:,}  (−{rid:.1f}%)  ✓", "ok")
        self._aggiorna_stats()
        self._status(f"Completato: {dec:,} punti  (riduzione {rid:.1f}%)")
        self.progress_var.set(100)
        render_preview(self._canvas_dec, self.punti_decimati, C["green"],
                       "DECIMATA", self._lbl_dec)
        self.btn_decima.winfo_children()[0].config(state="normal")
        self.btn_salva.winfo_children()[0].config(state="normal", fg=C["yellow"])
        self.btn_salva.config(bg=C["yellow"])

    # ─── SALVA OUTPUT ─────────────────────────────────────────

    def _salva_output(self):
        if self.punti_decimati is None:
            messagebox.showwarning("Nessun risultato", "Esegui prima la decimazione.")
            return
        fmt = self.output_fmt_var.get()
        ext = f".{fmt}"
        path = filedialog.asksaveasfilename(
            title="Salva output",
            defaultextension=ext,
            filetypes=[(fmt.upper(), f"*{ext}"), ("Tutti i file", "*.*")]
        )
        if not path:
            return

        def _task():
            try:
                self._status("Scrittura file…")
                self._log(f"Salvataggio {fmt.upper()}: {Path(path).name}", "info")
                if fmt == "dxf":
                    scrivi_dxf(path, self.punti_decimati, self.layer_var.get())
                    size = Path(path).stat().st_size / 1024
                    self.after(0, lambda: self._log(
                        f"File DXF salvato  ({size:.1f} KB)  ✓", "ok"))
                else:
                    scrivi_shp(path, self.punti_decimati)
                    shp_size = Path(path).stat().st_size / 1024
                    self.after(0, lambda: self._log(
                        f"File SHP salvato  ({shp_size:.1f} KB + .shx + .dbf)  ✓", "ok"))
                self.after(0, lambda: self._status("File salvato."))
            except Exception as e:
                self.after(0, lambda: self._log(f"ERRORE salvataggio: {e}", "err"))
                self.after(0, lambda: self._status("Errore nel salvataggio."))

        threading.Thread(target=_task, daemon=True).start()

    # ─── STATISTICHE ─────────────────────────────────────────

    def _aggiorna_stats(self):
        lines = []
        if self.punti_originali is not None:
            p = self.punti_originali
            lines.append(f"ORIGINALE   {len(p):>10,} pt")
            lines.append(f"  X  [{p[:,0].min():.3f} … {p[:,0].max():.3f}]")
            lines.append(f"  Y  [{p[:,1].min():.3f} … {p[:,1].max():.3f}]")
            lines.append(f"  Z  [{p[:,2].min():.3f} … {p[:,2].max():.3f}]")
        if self.punti_decimati is not None:
            p = self.punti_decimati; o = self.punti_originali
            rid = (1 - len(p)/len(o))*100
            lines.append(f"DECIMATA    {len(p):>10,} pt")
            lines.append(f"  Riduzione:   {rid:.1f}%")
        self.lbl_stats.config(text="\n".join(lines) if lines else "—")

    # ─── LOG & STATUS ─────────────────────────────────────────

    def _log(self, msg, tag=""):
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"  {msg}\n", tag)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _status(self, msg):
        self.lbl_status.config(text=msg)


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()
