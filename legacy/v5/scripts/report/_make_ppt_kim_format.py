"""Rebuild RF briefing on the 김종원 lab-meeting master."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import shutil
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE = "/home/robust_lab/jw_workspace/SICM/paper/20261014_김종원.pptx"
OUT = "/home/robust_lab/jw_workspace/SICM/paper/RF_indoor_source_seeking.pptx"
FIGS = "/home/robust_lab/jw_workspace/SICM/paper/figs"
KIM = "/tmp/kim_figs"

NAVY = RGBColor(0x0E, 0x28, 0x41)
ACCENT = RGBColor(0x15, 0x60, 0x82)
ORANGE = RGBColor(0xE9, 0x71, 0x32)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLACK = RGBColor(0x00, 0x00, 0x00)
PALE = RGBColor(0xE8, 0xE8, 0xE8)
GREEN = RGBColor(0x19, 0x6B, 0x24)

L_TITLE, L_OBJECT, L_BLANK = 0, 1, 2
L_SECTION, L_TWO, L_TITLE_ONLY = 3, 4, 6


def delete_all_slides(prs):
    sld_id_lst = prs.slides._sldIdLst
    for sld_id in list(sld_id_lst):
        r_id = sld_id.get(qn("r:id"))
        prs.part.drop_rel(r_id)
        sld_id_lst.remove(sld_id)


def font_run(run, size=18, bold=False, color=BLACK, latin="Times New Roman", ea="맑은 고딕"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = latin
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag, face in (("a:latin", latin), ("a:ea", ea), ("a:cs", ea)):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", face)


def set_title(slide, text, size=32):
    tf = slide.shapes.title.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    font_run(run, size, True, NAVY)


def set_bullets(placeholder, items, size=18):
    tf = placeholder.text_frame
    tf.word_wrap = True
    tf.clear()
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.clear()
        p.level = level
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = text
        font_run(run, size if level == 0 else size - 2, False, BLACK)


def add(prs, layout):
    return prs.slides.add_slide(prs.slide_layouts[layout])


def maybe_picture(slide, path, *args, **kwargs):
    from pathlib import Path as _P
    if _P(path).exists():
        slide.shapes.add_picture(path, *args, **kwargs)
        return True
    print("skip missing figure", path)
    return False


def add_table(slide, rows, left, top, width, height, size=13):
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, left, top, width, height)
    tbl = shp.table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            header = i == 0
            font_run(run, size - 1 if header else size, header, WHITE if header else BLACK)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if header else (PALE if i % 2 else WHITE)
    return shp


def body_ph(slide, idx=1):
    return slide.placeholders[idx]


def build():
    shutil.copy(TEMPLATE, OUT)
    prs = Presentation(OUT)
    delete_all_slides(prs)

    # 1 Contents
    s = add(prs, L_OBJECT)
    set_title(s, "Contents")
    set_bullets(body_ph(s), [
        "SISO vs MIMO setup  —  one-way reception ≠ SISO",
        "Advantage of RF  —  vs WiFi / BLE / UWB / mmWave loc (cited)",
        "Protocol  —  17 maps → 8 / 4 / 7, exception-free spawn, easy · modest · hard",
        "Input state  —  o_t ∈ ℝ⁵⁸ RF-only; map / source / geodesic never in",
        "Method  —  DAgger teacher → PPO fine-tune (encoder/STOP freeze)",
        "Result  —  seen maps (train + Sands1/Sisters1), DAgger-only unseen is low",
        "Next  —  난이도별 헤드 · mixed DAgger · STOP 분리 (적용 / 시도)",
    ], 20)

    # 2 SISO vs MIMO conceptual
    s = add(prs, L_TWO)
    set_title(s, "SISO vs MIMO")
    set_bullets(body_ph(s, 1), [
        "Not the same axis as one-way vs two-way",
        "SISO / SIMO / MIMO = #antennas at each end",
        "Simplex / duplex = who transmits",
        "This task: source broadcasts, agent only receives",
        ("→ one-way downlink, not SISO", 1),
    ], 16)
    set_bullets(body_ph(s, 2), [
        "If the beacon has 1 antenna: physically SIMO (1 Tx × 4 Rx)",
        "Our simulator places a 4-element ULA on the source too",
        "→ H ∈ ℂ⁴ˣ⁴  (AoD, rank, singular values)",
        "That extra MIMO structure is a modeling choice",
        "Fair ablation: 1×1 power vs 1×4 SIMO vs 4×4",
    ], 16)

    # 3 antenna table + MIMO figure
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "SISO / SIMO / MISO / MIMO")
    add_table(s, [
        ["Sys", "Tx", "Rx", "This task"],
        ["SISO", "1", "1", "RSSI / |h| only — LoS gradient"],
        ["SIMO", "1", "multiple", "Real beacon + robot array; DoA"],
        ["MISO", "multiple", "1", "Not our setting"],
        ["MIMO", "multiple", "multiple", "Simulated 4×4 CSI (source ULA)"],
    ], Inches(0.5), Inches(1.35), Inches(7.4), Inches(4.4))
    maybe_picture(s, f"{KIM}/s03_6.png", Inches(8.1), Inches(1.5), width=Inches(4.7))

    # 4 problem redefine
    s = add(prs, L_TWO)
    set_title(s, "Redefining the Problem")
    set_bullets(body_ph(s, 1), [
        "AirTag: phone receives BLE and uses spatial differences",
        "We drop vision and expand the sensing to RF",
        "Map / LiDAR / source coordinates are never in the policy",
        "Success = STOP ≤ 1 m, geodesic ≤ 1 m, and a clear ray to the source",
        "Observation is 58-d CSI + multipath + pose + prev action",
    ], 16)
    try:
        maybe_picture(s, f"{KIM}/s03_3.png", Inches(7.2), Inches(2.0), width=Inches(3.6))
    except Exception:
        pass

    # 5 CSI intro
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Introduction of MIMO CSI")
    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.25), Inches(12.2), Inches(1.3)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Wireless Channel & Channel State Information (2.4 GHz, ULA λ/2)"
    font_run(r, 18, True, ACCENT)
    maybe_picture(s, f"{KIM}/s05_3.png", Inches(0.6), Inches(2.5), width=Inches(6.2))
    maybe_picture(s, f"{KIM}/s07_3.png", Inches(7.1), Inches(2.6), width=Inches(5.5))

    # 6 multipath
    s = add(prs, L_OBJECT)
    set_title(s, "Why CSI is not a distance sensor")
    set_bullets(body_ph(s), [
        "Indoors there is not a single path from transmitter to receiver",
        "Direct path + wall transmission (−18 dB / crossing) + specular reflections",
        "CSI points roughly along Euclidean direction; the feasible path must detour",
        "That is why pure PPO (reward only) collapses: the observation lies",
        "Advantage of 4×4 H: amplitude/phase grid, singular values, AoA — not a better range",
        "Advantage = whether a detour is needed in NLOS, implied by spatial CSI",
    ], 18)

    # 7 architecture
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Policy — Scene Memory Transformer")
    maybe_picture(s, f"{KIM}/s10_2.png", Inches(1.1), Inches(1.2), width=Inches(10.9))

    # 8 CSI features
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Observation vector (58-d, RF-only)")
    add_table(s, [
        ["Block", "dim", "Content", "Role"],
        ["CSI from 4×4 H", "37", "log|H| 16, ∠H/π 16, log σ 4, log mean |h|² 1", "range / walls / spatial rank"],
        ["RF multipath", "13", "K-factor, RMS delay, n_paths, AoA (cos,sin), 8-bin hist", "NLOS / corner cue"],
        ["Collision", "1", "hard / graze flag from last step", "contact, not LiDAR"],
        ["Prev. action", "2", "(cos θ, sin θ) actually executed", "short-term motor memory"],
        ["Ego pose", "5", "start-relative (x,y)/20 m, (cos ψ, sin ψ), t/500", "egocentric; no world frame"],
        ["SMT memory", "16×58", "last 16 observations (recurrent, not a new sensor)", "POMDP history"],
    ], Inches(0.35), Inches(1.25), Inches(12.6), Inches(5.4), size=12)

    s = add(prs, L_OBJECT)
    set_title(s, "Input state — 넣지 않는 것 (privileged only)")
    set_bullets(body_ph(s), [
        "Occupancy map / LiDAR / wall count  —  교사 BFS와 spawn 난이도에만 사용",
        "Source (x, y) and geodesic remaining  —  보상·STOP 판정·SPL 계산용, 관측 아님",
        "LOS 라벨, extra m, detour ratio  —  시나리오 필터. 정책은 CSI로만 추론",
        "월드 절대좌표  —  pose는 에피소드 시작점 기준 상대량만",
        "그래서 CSI ≠ 거리센서: 같은 3 m라도 LOS 방 vs 벽 뒤 복도는 H가 다름",
        "교사 라벨 = geodesic heading + STOP (1 m disc, 직선에 벽 없음). 입력에 안 씀",
    ], 18)

    # 9 RF vs WiFi vs MW
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Advantage of RF — why this band / this task")
    add_table(s, [
        ["", "WiFi / BLE loc.", "UWB loc.", "Microwave / 60 GHz", "RF seeking (ours)"],
        ["Goal", "(x, y) of device", "(x, y) of tag", "(x, y) / SLAM", "walk to unknown source"],
        ["Need", "radio map + APs", "synced anchors", "LOS or many APs", "one emitter, no map"],
        ["Walls", "usable @ 2.4 GHz", "NLOS range bias", "12–67 dB loss", "still observable"],
        ["Dark / smoke", "ok (radio)", "ok (radio)", "ok if LOS", "ok (radio)"],
        ["Typical error", "0.4–3 m  (x,y)", "cm if LOS", "sub-m if LOS", "Succ @ 1 m + SPL"],
        ["Cite", "DeepFi, SpotFi, Horus", "Alarifi, Marano", "NIST 60 GHz, ITU-R", "Atanasov; this work"],
    ], Inches(0.2), Inches(1.18), Inches(12.95), Inches(4.55), size=12)
    tb = s.shapes.add_textbox(Inches(0.4), Inches(5.85), Inches(12.5), Inches(0.9)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Loc. papers answer “where am I / where is the tag?”  We answer “how do I walk there?”  "
              "Same 2.4 GHz ISM as WiFi, but no fingerprint DB, no known AP pose, no camera.  "
              "60 GHz / vision die at the first wall; 2.4 GHz does not.")
    font_run(r, 14, False, BLACK)

    # 10 why RF wins the comparison
    s = add(prs, L_OBJECT)
    set_title(s, "Advantage of RF — three claims (with citations)")
    set_bullets(body_ph(s), [
        "Penetration.  2.4 GHz building-entry ~11 dB (ITU-R P.2346).  Our wall model 18 dB/crossing.  "
        "60 GHz: plaster 12–32 dB, wood door 26–41 dB, exterior 30–67 dB (NIST).  Optics: 0.",
        "No infrastructure at test.  DeepFi / Horus / FuFi need a site-survey radio map.  "
        "SpotFi / ArrayTrack need several APs with known pose.  UWB needs anchors.  "
        "We have one unknown beacon.",
        "Seeking ≠ localization.  CSI loc reports mean distance error of a coordinate "
        "(DeepFi 0.95 m, FuFi 0.65 m, SpotFi median 0.40 m).  We report STOP-Success and SPL "
        "(Anderson 2018).  A 0.65 m locator still has no path around walls.",
        "Vs RSSI gradient seeking (Atanasov ICRA 2012; Wadhwa Allerton 2011): they climb |h| "
        "and typically use LiDAR for obstacles.  Euclidean power ≠ geodesic.  CSI spatial structure is the extra cue.",
    ], 15)

    # 11 comparison group cited
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Comparison group — cited localization / seeking")
    add_table(s, [
        ["Family", "Paper", "Metric (reported)", "Infrastructure", "vs this work"],
        ["WiFi RSSI FP", "Horus, MobiSys ’05", "MDE 1.54 / 2.60 m*", "radio map, APs", "loc, not a policy"],
        ["WiFi CSI FP", "DeepFi, TVT ’17", "MDE 0.95 / 1.81 m", "offline survey", "loc, not a policy"],
        ["WiFi CSI FP", "FuFi, Sensors ’23", "MDE 0.65 m", "full CSI map", "loc, not a policy"],
        ["WiFi AoA", "SpotFi, SIGCOMM ’15", "median 0.40 m", "multi AP, known pose", "loc; needs APs"],
        ["WiFi AoA", "ArrayTrack, NSDI ’13", "med. 0.23 m (6 AP)", "custom multi-AP", "loc; hardware"],
        ["BLE RSSI FP", "Faragher, JSAC ’15", "<2.6 m @ 95%", "1 beacon / 30 m²", "loc; dense beacons"],
        ["UWB ToA", "Alarifi Surv. ’16; Marano ’10", "cm LOS; NLOS bias", "synced anchors", "loc; install cost"],
        ["60 GHz / MW", "NIST penet.; Palacios ’18", "sub-m if LOS", "LOS / many APs", "walls kill the link"],
        ["RF RSS seek", "Atanasov, ICRA ’12", "gradient to source", "often LiDAR too", "seek, power-only"],
        ["RF CSI seek", "this work", "Succ@1 m, SPL", "no map, 1 source", "policy, RF-only"],
    ], Inches(0.12), Inches(1.12), Inches(13.1), Inches(5.35), size=10)
    tb = s.shapes.add_textbox(Inches(0.3), Inches(6.5), Inches(12.7), Inches(0.3)).text_frame
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = "*Horus numbers as re-run by Wang et al. (DeepFi, Table I).  Survey: Zafari et al., IEEE COMST 2019."
    font_run(r, 11, False, BLACK)

    # 11 dataset split
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Protocol — 17 ADWA maps → 8 train / 4 val / 7 test")
    maybe_picture(s, f"{KIM}/s09_4.png", Inches(0.4), Inches(1.15), width=Inches(12.4))
    box = s.shapes.add_textbox(Inches(0.5), Inches(4.55), Inches(12.3), Inches(2.2))
    tf = box.text_frame
    tf.word_wrap = True
    lines = [
        ("train (8)  Cantwell, Edgemere, Eudora, Greigsville, Pablo, Ribera, Sands1, Sisters1", 15, True),
        ("val seen (2)  Sands1, Sisters1  —  overlap train, seen-map report  |  val unseen (2)  Sands2, Scioto1", 15, False),
        ("test (7)  Eastville, Mosquito, Scioto2, Sisters2, Swormville, Denmark, Elmira  —  never in train or selection", 15, False),
        ("Val grew 2→4 by overlapping 2 train maps. Test grew 5→7. Paired floors stay split (Sands/Sisters/Scioto 1 vs 2).", 14, False),
    ]
    for i, (t, sz, b) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = t
        font_run(run, sz, b, NAVY if b else BLACK)

    # 12 difficulty
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Protocol — spawn difficulty (not Euclidean-only)")
    add_table(s, [
        ["Stage", "Geodesic", "LOS", "Walls on ray", "Detour geo/euc", "Extra geo−euc", "Measured (train)"],
        ["easy", "2.5 – 5.0 m", "must be open", "exactly 0", "≤ 1.20", "≤ 0.6 m", "geo ~3.3 m, walls 0, LOS 0%"],
        ["modest", "5.0 – 8.0 m", "must be blocked", "≥ 1", "1.15 – 1.50", "1.0 – 3.0 m", "geo ~6.2 m, walls ~1.4"],
        ["hard", "8.0 – 14.0 m", "must be blocked", "≥ 1", "≥ 1.40", "≥ 2.5 m", "geo ~9.2 m, walls ~2.2"],
    ], Inches(0.25), Inches(1.25), Inches(12.8), Inches(3.5))
    tb = s.shapes.add_textbox(Inches(0.5), Inches(5.0), Inches(12.3), Inches(1.6)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Bands are disjoint (no geo overlap, no relaxed fallback). Hard requires ≥1 wall AND ≥2.5 m extra path. "
              "If a building cannot spawn that band, try another building — never mix difficulties. "
              "Maps: native PNG, 1 cm/px, no downsample.")
    font_run(r, 16, False, BLACK)

    s = add(prs, L_OBJECT)
    set_title(s, "Protocol — 예외 시나리오는 완화하지 않고 버림")
    set_bullets(body_ph(s), [
        "이전 예외: 난이도 조건을 못 채우면 geo 구간만 맞추고 통과 → easy에 벽이 섞임",
        "지금: _accept_spawn 실패 시 다른 건물 재시도 (12회). 그래도 없으면 RuntimeError",
        "teacher_solvable: geodesic ≤ 0.85 × max_steps × 0.3 m. 교수가 못 끝나는 spawn 금지",
        "난이도 밴드 겹침 없음 (geo 2.5–5 / 5–8 / 8–14 m). modest·hard는 벽 ≥1 필수",
        "실측 spawn: easy walls=0 LOS 0%; modest walls~1.4 LOS 100%; hard walls~2 extra~3.5 m",
        "성공도 예외 없음: STOP ∧ euc≤1 m ∧ geo≤1 m ∧ 송신기까지 직선에 벽 없음",
    ], 17)

    # 13 DAgger
    s = add(prs, L_OBJECT)
    set_title(s, "DAgger — privileged teacher")
    set_bullets(body_ph(s), [
        "Teacher: map BFS heading + STOP in the 1 m disc with a clear ray (never in the observation)",
        "Student: RF-only policy. Labels are always the teacher; executed action mixes with β",
        "Ross et al., AISTATS 2011  —  query expert on states the policy actually visits",
        "STOP is terminal; miss penalty  −(0.5 + 1.0·d_geo)  so early STOP is not cheaper than timeout",
        "Non-terminal dwell STOP stacked the penalty and blew up the critic → discarded",
    ], 18)

    # 14 PPO FT
    s = add(prs, L_OBJECT)
    set_title(s, "DAgger + PPO fine-tune")
    set_bullets(body_ph(s), [
        "Pre-train: DAgger on every stage (not easy-only). v3: no early gate, hard 5×24 episodes",
        "Fine-tune: PPO heading-only; freeze encoder + STOP; greedy STOP; BC on the DAgger buffer",
        "v2 (BC 0.3–0.5, lr 1e-4, early gate) — IL+FT did not beat DAgger-only",
        "v3: BC=1.0, PPO lr=3e-5, val-selected ckpt per difficulty, restore stage-best, 3 seeds",
        "If PPO is trained from scratch, CSI POMDP states leave the expert support → garbage STOP",
        "Collapse we measured: shared SMT encoder drifts → STOP logit > 0 at spawn → freeze",
    ], 16)

    # 15 IL vs FT
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — Teacher ceiling  (n=32, SPL ≤ 1)")
    add_table(s, [
        ["Difficulty", "train", "val_seen", "val_unseen", "test", "test SPL"],
        ["easy  LOS, 0 walls, 2.5–5 m", "96.9%", "100%", "96.9%", "93.8%", "0.81"],
        ["modest  NLOS, ≥1 wall, 5–8 m", "75.0%", "71.9%", "90.6%", "75.0%", "0.70"],
        ["hard  NLOS, ≥1 wall, 8–14 m", "84.4%", "90.6%", "71.9%", "65.6%", "0.63"],
    ], Inches(0.3), Inches(1.25), Inches(12.7), Inches(3.2))
    tb = s.shapes.add_textbox(Inches(0.5), Inches(4.7), Inches(12.3), Inches(1.8)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Teacher = map BFS heading + STOP@1 m. Privileged ceiling, not a policy score. "
              "SPL = (geo − 1 m) / path, clipped to [0, 1] (success is the 1 m disc, not the source cell). "
              "Hard test 65.6% is timeout in long NLOS detours — that is the env ceiling the RF policy cannot beat.")
    font_run(r, 15, False, BLACK)

    # 16 DAgger-only
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — DAgger-only unseen is low  (v2, n=32)")
    add_table(s, [
        ["DAgger-only", "train", "val_seen", "val_unseen", "test", "test SPL"],
        ["easy  (trained on easy)", "71.9%", "53.1%", "62.5%", "46.9%", "0.29"],
        ["modest  (trained on modest)", "25.0%", "25.0%", "37.5%", "21.9%", "0.09"],
        ["hard  (trained on hard)", "9.4%", "25.0%", "12.5%", "18.8%", "0.10"],
    ], Inches(0.3), Inches(1.2), Inches(12.7), Inches(3.0), size=13)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(4.4), Inches(12.3), Inches(2.2)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Headline: DAgger-only on unseen maps is far below the teacher. "
              "The clone never observes the map — CSI is not a geodesic sensor. "
              "아래 seen-map / strict-test 표가 랩미팅 본결과 (벽 너머 STOP 제외).")
    font_run(r, 15, False, BLACK)

    # 17 difficulty × method
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — 난이도별  Teacher vs DAgger vs IL+FT")
    add_table(s, [
        ["Policy", "Diff", "train", "val_seen", "val_unseen", "test"],
        ["Teacher n=32", "easy", "96.9%", "100%", "96.9%", "93.8%"],
        ["DAgger-only n=32", "easy", "71.9%", "53.1%", "62.5%", "46.9%"],
        ["IL+FT n=32", "easy", "81.2%", "65.6%", "65.6%", "46.9%"],
        ["Teacher n=32", "modest", "75.0%", "71.9%", "90.6%", "75.0%"],
        ["DAgger-only n=32", "modest", "25.0%", "25.0%", "37.5%", "21.9%"],
        ["IL+FT n=32", "modest", "31.2%", "40.6%", "25.0%", "21.9%"],
        ["Teacher n=32", "hard", "84.4%", "90.6%", "71.9%", "65.6%"],
        ["DAgger-only n=32", "hard", "9.4%", "25.0%", "12.5%", "18.8%"],
        ["IL+FT n=32", "hard", "6.2%", "21.9%", "28.1%", "25.0%"],
    ], Inches(0.2), Inches(1.15), Inches(12.9), Inches(5.05), size=11)
    tb = s.shapes.add_textbox(Inches(0.35), Inches(6.3), Inches(12.5), Inches(0.5)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("위 표는 유클리드 STOP 기준 n=32 (strict 이전). 랩미팅 본결과는 다음 두 장: seen-map / strict test.")
    font_run(r, 13, False, BLACK)

    # 18 IL+FT curriculum trace
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — v2 IL+FT 학습 로그 (DAgger every stage + 20k PPO)")
    add_table(s, [
        ["Phase", "step", "train Succ", "val Succ", "test Succ", "note"],
        ["dagger-easy-1 (gate)", "0.8k", "87.5%", "75.0%", "50.0%", "best val; selected"],
        ["end-easy PPO", "22.9k", "62.5%", "75.0%", "25.0%", "PPO did not lift test"],
        ["dagger-modest-1", "26.0k", "37.5%", "0.0%", "0.0%", "unseen 0%"],
        ["end-modest PPO", "48.1k", "0.0%", "25.0%", "12.5%", "FT still weak"],
        ["dagger-hard-1", "50.6k", "12.5%", "25.0%", "25.0%", "gate 10% barely"],
        ["end-hard PPO", "72.6k", "12.5%", "25.0%", "0.0%", "test 0%"],
    ], Inches(0.25), Inches(1.2), Inches(12.8), Inches(3.8), size=12)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(5.15), Inches(12.3), Inches(1.5)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Online eval n=8 (noisy). Final n=16/32 in the previous slides. "
              "v2 PPO never beat the DAgger clone on test. NLOS heading error stayed ~120°. PPO is not the bottleneck.")
    font_run(r, 15, False, BLACK)

    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — seen maps  (strict success, n=32)")
    add_table(s, [
        ["Policy", "Diff", "train (8 maps)", "val_seen (Sands1, Sisters1)"],
        ["Teacher", "easy", "96.9%", "100%"],
        ["DAgger-only", "easy", "59.4%", "43.8%"],
        ["IL+FT", "easy", "71.9%", "43.8%"],
        ["Teacher", "modest", "75.0%", "65.6%"],
        ["DAgger-only", "modest", "15.6%", "12.5%"],
        ["IL+FT", "modest", "28.1%", "18.8%"],
        ["Teacher", "hard", "84.4%", "90.6%"],
        ["DAgger-only", "hard", "9.4%", "15.6%"],
        ["IL+FT", "hard", "6.2%", "15.6%"],
    ], Inches(0.4), Inches(1.15), Inches(12.5), Inches(5.0), size=12)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(6.25), Inches(12.3), Inches(0.55)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Seen = 학습에 나온 맵. val_seen은 train과 겹치는 2개만. easy는 어느 정도 따라감. "
              "modest/hard는 본 맵에서도 교사 대비 크게 낮음 → 우회를 CSI가 못 배움.")
    font_run(r, 14, False, BLACK)

    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — test 7 maps  (strict success, n=32)")
    add_table(s, [
        ["Policy", "easy test", "modest test", "hard test"],
        ["Teacher (map BFS)", "93.8%  [80–98]", "75.0%  [58–87]", "65.6%  [48–80]"],
        ["DAgger-only", "37.5%  [23–55]", "21.9%  [11–39]", "18.8%  [9–35]"],
        ["IL+FT (DAgger+PPO)", "43.8%  [28–61]", "18.8%  [9–35]", "15.6%  [7–32]"],
    ], Inches(0.4), Inches(1.3), Inches(12.5), Inches(3.2), size=14)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(4.7), Inches(12.3), Inches(1.8)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("Denmark, Elmira를 test에 편입 (구 train 10→8). 한 번도 학습·선택에 안 쓴 7맵. "
              "DAgger-only unseen이 낮다: easy 38% vs 교사 94%, modest 22% vs 75%, hard 19% vs 66%. "
              "IL+FT는 easy에서만 약간 이득. NLOS에서는 PPO가 클론을 못 이김. "
              "성공 = STOP ∧ euc≤1 m ∧ geo≤1 m ∧ LOS.")
    font_run(r, 16, False, BLACK)

    # 19 metrics definition
    s = add(prs, L_OBJECT)
    set_title(s, "Evaluation metrics — 우리가 쓰는 지표")
    set_bullets(body_ph(s), [
        "Success  S  —  STOP with Euclidean ≤ 1 m, geodesic ≤ 1 m, and no wall on the ray (terminal)",
        "SPL  (Anderson et al. 2018)   (1/N) Σ  S_i · ℓ_i / max(p_i, ℓ_i)",
        ("ℓ = geodesic to the 1 m disc (geo − 1 m),  p = path length travelled; clip SPL ≤ 1", 1),
        "Return  —  discounted env reward (includes miss penalty −(0.5 + 1.0·d_geo))",
        "Remaining geodesic, collision count, stop_rate  —  logged per episode",
        "Habitat PointNav uses the same pair (Success + SPL) with τ = 0.2 m and a STOP action",
        "Anderson: τ ≈ 2× body width; our 1 m is a source-seeking radius, not a body-width rule",
    ], 16)

    # 20 related-work metrics
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Related work — 평가 Metric 비교")
    add_table(s, [
        ["Work", "Task", "Metric", "Reported", "Relation to us"],
        ["Anderson et al. 2018", "Embodied nav", "Success (STOP@τ), SPL", "protocol paper", "We follow this pair"],
        ["Habitat PointNav", "RGB/depth nav", "Succ τ=0.2 m, SPL", "benchmark", "Same STOP + geodesic SPL"],
        ["DeepFi  TVT 2017", "CSI fingerprint loc", "Mean dist. error", "0.95 m / 1.81 m", "Loc error, no path"],
        ["FuFi  Sensors 2023", "Full CSI fingerprint", "MDE", "0.65 m", "Loc error, no path"],
        ["CSI-MIMO / FIFS", "CSI fingerprint", "MDE", "1.10 / 1.62 m", "Loc error, no path"],
        ["MaMIMO CNN  2019", "Massive-MIMO CSI loc", "Mean error", "24–55 mm", "Dense array loc"],
        ["MaMIMO-OFDM", "MPC fingerprint", "MAE", "1.6–2.5 cm", "cm-level loc"],
        ["Kouma et al. 2025", "RSSI + A* robot", "Corner success", "~50%; MAE 0.51 m", "Closest robot nav"],
        ["Ross et al. 2011", "DAgger IL", "Falls / lap, acc.", "0 falls @ 15 agg", "Our IL = Succ/SPL"],
    ], Inches(0.15), Inches(1.15), Inches(13.0), Inches(5.15), size=10)
    tb = s.shapes.add_textbox(Inches(0.3), Inches(6.35), Inches(12.7), Inches(0.45)).text_frame
    tb.word_wrap = True
    p = tb.paragraphs[0]
    r = p.add_run()
    r.text = ("CSI loc papers report a coordinate error. We never output (x,y) — Success/SPL measure a STOP policy around walls. "
              "DeepFi 0.95 m MDE is the same order as our 1 m STOP radius, but is not a navigation score.")
    font_run(r, 12, False, BLACK)

    # 17 trajectories
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — one greedy success per difficulty")
    caps = [
        (f"{FIGS}/easy_rf.png", "easy  Edgemere  geo 2.6 m  walls 0  LOS"),
        (f"{FIGS}/modest_rf.png", "modest  Cantwell  geo 6.5 m  walls 2  NLOS"),
        (f"{FIGS}/hard_rf.png", "hard  Greigsville  geo 9.7 m  walls 1  NLOS"),
    ]
    for i, (path, cap) in enumerate(caps):
        x = Inches(0.35 + i * 4.3)
        maybe_picture(s, path, x, Inches(1.25), width=Inches(4.15))
        tb = s.shapes.add_textbox(x, Inches(6.35), Inches(4.15), Inches(0.4)).text_frame
        p = tb.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = cap
        font_run(r, 11, True, NAVY)

    # policy GIFs stills: DAgger miss vs IL+FT success, same unseen spawn
    s = add(prs, L_TITLE_ONLY)
    set_title(s, "Result — same unseen spawn: DAgger miss vs IL+FT")
    pol = [
        (f"{FIGS}/policy_v2_easy_test.png", "easy  Swormville  DAgger miss / IL+FT success"),
        (f"{FIGS}/policy_v2_modest_test.png", "modest  Elmira  1 wall, DAgger wanders"),
        (f"{FIGS}/policy_v2_hard_test.png", "hard  Scioto2  4 walls, DAgger timeouts"),
    ]
    for i, (path, cap) in enumerate(pol):
        y = Inches(1.15 + i * 1.85)
        maybe_picture(s, path, Inches(0.3), y, width=Inches(8.8))
        tb = s.shapes.add_textbox(Inches(9.2), y + Inches(0.55), Inches(4.0), Inches(1.1)).text_frame
        tb.word_wrap = True
        p = tb.paragraphs[0]
        r = p.add_run()
        r.text = cap
        font_run(r, 14, True, NAVY)

    # 18 planned
    s = add(prs, L_OBJECT)
    set_title(s, "Next — 적용 / 시도")
    set_bullets(body_ph(s), [
        "1 난이도별 정책 헤드 분리 적용",
        "2 easy 궤적을 modest/hard DAgger 버퍼에 혼합 적용",
        "3 NLOS에서 PPO 제외, 본결과는 DAgger vs 교사 적용",
        "4 STOP과 항법 분리, geodesic·LOS일 때만 STOP 적용",
        "5 NLOS intensity 보상 제거 적용",
        "6 LOS/벽 수/우회거리 보조손실 시도",
        "7 hard DAgger 10회×40ep, β 완만 감소 시도",
        "8 충돌 접선 이동·RSS 이력 관측 추가 시도  ·  인코더 언프리즈 PPO는 하지 않음",
    ], 16)

    # 19 answered checklist
    s = add(prs, L_OBJECT)
    set_title(s, "Checklist (from last meeting) — status")
    set_bullets(body_ph(s), [
        "SISO vs MIMO advantages  →  one-way SIMO-capable; 4×4 is extra; ablation next",
        "WiFi / microwave / RF  →  cited: DeepFi/SpotFi/UWB/NIST 60 GHz; RF = seek, no map",
        "Input state  →  58-d CSI+multipath+collision+prev+pose; map/source/geo never in",
        "Seen maps (strict n=32)  →  easy train DAgger 59% / IL+FT 72% vs teacher 97%",
        "DAgger-only test (strict)  →  easy 38% vs 교사 94%; modest 22% vs 75%; hard 19% vs 66%",
        "17 envs → 8 train / val 4 = Sands1·Sisters1 (seen) + Sands2·Scioto1 / test 7",
        "easy / modest / hard  →  예외 spawn 버림, 밴드 겹침 없음, 성공에 LOS 조건",
        "Teacher test  →  easy 94%, modest 75%, hard 66%  (timeout, not wrong STOP)",
        "Metrics  →  Success+SPL (Anderson/Habitat), not CSI fingerprint MDE",
    ], 16)

    # References
    s = add(prs, L_OBJECT)
    set_title(s, "References — comparison group")
    set_bullets(body_ph(s), [
        "Zafari, Gkelias, Leung, IEEE Commun. Surveys & Tutorials 21(3), 2019.  (survey: WiFi / BLE / RFID / UWB)",
        "Youssef, Agrawala, MobiSys 2005.  Horus WLAN location.   Wang et al., IEEE TVT 2017.  DeepFi CSI FP.",
        "Kotaru, Joshi, Bharadia, Katti, SIGCOMM 2015.  SpotFi.   Xiong, Jamieson, NSDI 2013.  ArrayTrack.",
        "Faragher, Harle, IEEE JSAC 2015.  BLE fingerprinting.   Sensors 2023.  FuFi full-CSI FP, MDE 0.65 m.",
        "Alarifi et al., Sensors 16(5):707, 2016.  UWB survey.   Marano et al., IEEE JSAC 2010.  UWB NLOS bias.",
        "NIST, Penetration loss at 60 GHz (I2I / O2I).   ITU-R P.2040; ITU-R P.2346 (2.4 GHz entry ~11 dB).",
        "Atanasov, Le Ny, Pappas, ICRA 2012.  Stochastic RF source seeking.   Wadhwa et al., Allerton 2011.",
        "Anderson et al., arXiv:1807.06757, 2018.  Success + SPL  (our navigation metric).",
    ], 14)

    # Q&A
    s = add(prs, L_SECTION)
    set_title(s, "Q&A", 54)
    set_bullets(body_ph(s), [
        "Robust Physical AI & Robotics Lab.",
        "RF-only indoor source seeking  ·  28 Oct 2026",
    ], 20)

    prs.save(OUT)
    for dest in (
        "/home/robust_lab/Desktop/RF_indoor_source_seeking.pptx",
        "/home/robust_lab/Downloads/RF_indoor_source_seeking.pptx",
    ):
        shutil.copy2(OUT, dest)
        print("copied", dest)
    print("wrote", OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
