# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Draws the diagrams in docs/ as SVG: light and dark, English and Korean. No dependencies.

python docs/make_diagrams.py
"""
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "'Segoe UI','Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',Helvetica,Arial,sans-serif"
MONO = "Consolas,'SF Mono',Menlo,monospace"
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", sub="#59636e", wire="#6e7781", data=("#f6f8fa", "#8c959f"), ours=("#dafbe1", "#1a7f37"),
                  blas=("#ddf4ff", "#0969da"), lora=("#fbefff", "#8250df"), bad="#cf222e", bars=("#0969da", "#bc4c00"), on=("#ffffff", "#ffffff")),
    "dark": dict(bg="#0d1117", ink="#e6edf3", sub="#9198a1", wire="#9198a1", data=("#161b22", "#6e7681"), ours=("#12261e", "#3fb950"),
                 blas=("#0c2d4a", "#58a6ff"), lora=("#271c3f", "#a371f7"), bad="#ff7b72", bars=("#1f6feb", "#db6d28"), on=("#ffffff", "#0d1117")),
}
TEXT = {
    "en": dict(forward="Forward", backward="Backward", leg=("our Triton kernels", "cuBLAS FP8", "LoRA, computed in bf16", "data"),
               cast="FP8 cast", cast1="max → scale → round", mm="FP8 matmul", w="× Wᵀ (frozen, e4m3)", wt="× W (frozen, e4m3)",
               epi="LoRA add", la="dropout, M×K → M×r", lb="N×r", same="same kernel, e5m2", grad="LoRA gradients", grad1="dA, dB → optimizer",
               inside="Inside the FP8 cast", p1="pass 1: max", p1a="max |x| in each block", p1b="atomic max → one number", p2="pass 2: cast",
               p2a="x · scale → clamp", p2b="→ round → store", again="x is read a second time. No fp32 copy is ever written.",
               why="Why RTX 40 needed its own version", val="x · scale = 6.2533", tie="6.25 (halfway)", scale="not to scale",
               bad="Triton 3.8 and older on RTX 40: cut to fp16 first, it becomes exactly 6.25, and a tie rounds to 6.0",
               good="round once: 6.2533 is above halfway, so 6.5",
               runs="One full training run, RTX 5070 Ti Laptop", rows=("bf16", "FP8, patches 1 to 3", "with the fused MLP, 1 to 5"), mins="{} min", times="{}x",
               one="GPU time of one MLP, forward and backward, 4,096 tokens", kinds=("PEFT", "torch.addmm", "fused MLP"), parts=("FP8 matmul", "everything else"),
               mlp="One MLP, forward pass", before="PEFT: 26 steps, and most of them read and write a large tensor", after="Fused: 8 steps", leg3=("our Triton kernels", "cuBLAS FP8", "PyTorch"),
               ops=dict(max="max", cast="cast", mm="matmul", drop="dropout", A="× A", B="× B", s="× s", add="+", silu="silu", mul="×"),
               wide=(("cast + project", "x → FP8", "x·A, gate and up", "dropout"), ("add + SwiGLU", "LoRA add, twice", "silu, ×", "max of h"),
                     ("cast + project", "h → FP8", "h·A, down", "dropout"), ("LoRA add", "addmm")), of="of x"),
    "ko": dict(forward="순전파", backward="역전파", leg=("우리 트리톤 커널", "cuBLAS FP8", "LoRA (bf16으로 계산)", "데이터"),
               cast="FP8 변환", cast1="최댓값 → 스케일 → 반올림", mm="FP8 행렬곱", w="× Wᵀ (고정, e4m3)", wt="× W (고정, e4m3)",
               epi="LoRA 더하기", la="드롭아웃, M×K → M×r", lb="N×r", same="같은 커널, e5m2", grad="LoRA 기울기", grad1="dA, dB → 옵티마이저",
               inside="FP8 변환 커널 속", p1="1번째: 최댓값", p1a="블록마다 |x| 최댓값", p1b="하나로 모음 → 숫자 1개", p2="2번째: 변환",
               p2a="x · 스케일 → 자르기", p2b="→ 반올림 → 저장", again="x를 한 번 더 읽음. fp32 사본은 안 만듦.",
               why="RTX 40용을 따로 만든 이유", val="x · 스케일 = 6.2533", tie="6.25 (딱 중간)", scale="실제 비율 아님",
               bad="RTX 40 + 트리톤 3.8 이하: fp16으로 먼저 잘라서 딱 6.25가 되고, 중간값이라 6.0으로 내려감",
               good="한 번만 반올림: 6.2533은 중간보다 크니까 6.5",
               runs="학습 한 번 전체 시간, RTX 5070 Ti 노트북", rows=("bf16", "FP8, 패치 1~3", "MLP까지 합침, 패치 1~5"), mins="{}분", times="{}배",
               one="MLP 하나의 GPU 시간, 순전파 + 역전파, 4,096토큰", kinds=("PEFT", "torch.addmm", "합친 MLP"), parts=("FP8 행렬곱", "나머지 전부"),
               mlp="MLP 하나, 순전파", before="PEFT: 26단계, 대부분 큰 텐서를 읽고 씀", after="합친 뒤: 8단계", leg3=("우리 트리톤 커널", "cuBLAS FP8", "PyTorch"),
               ops=dict(max="최댓값", cast="변환", mm="행렬곱", drop="드롭아웃", A="× A", B="× B", s="× s", add="+", silu="silu", mul="×"),
               wide=(("변환 + 투영", "x → FP8", "x·A, gate와 up", "드롭아웃"), ("더하기 + SwiGLU", "LoRA 더하기 둘", "silu, ×", "h의 최댓값"),
                     ("변환 + 투영", "h → FP8", "h·A, down", "드롭아웃"), ("LoRA 더하기", "addmm")), of="x"),
}


RUNS = (1104, 484, 378)  # seconds, same order as "rows"
ONE_MLP = ((8.98, 11.02), (9.09, 8.55), (8.06, 3.18))  # ms in FP8 matmuls and in everything else, same order as "kinds"


class Svg:
    def __init__(self, w, h, theme):
        self.w, self.h, self.t, self.out = w, h, THEMES[theme], []

    def text(self, x, y, s, size=17, color=None, bold=False, anchor="middle", mono=False):
        weight = ' font-weight="600"' if bold else ""
        self.out.append(f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" fill="{color or self.t["ink"]}" '
                        f'text-anchor="{anchor}"{weight}>{escape(s)}</text>')

    def node(self, x, y, w, h, kind, title, lines=(), mono=None):
        fill, edge = self.t[kind]
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{edge}" stroke-width="2"/>')
        rows = [(title, 20, True, False)] + [(s, 16, False, False) for s in lines] + ([(mono, 14, False, True)] if mono else [])
        gap = 25
        top = y + h / 2 - gap * (len(rows) - 1) / 2 + 6
        for i, (s, size, bold, m) in enumerate(rows):
            self.text(x + w / 2, top + i * gap, s, size, edge if (i == 0 and kind != "data") else (self.t["sub"] if m else None), bold, mono=m)

    def wire(self, pts, color=None, arrow=True, r=12):
        c = color or self.t["wire"]
        d = f"M{pts[0][0]} {pts[0][1]}"
        for i in range(1, len(pts) - 1):
            (ax, ay), (bx, by), (cx, cy) = pts[i - 1], pts[i], pts[i + 1]
            s1, s2 = (bx > ax) - (bx < ax), (by > ay) - (by < ay)
            e1, e2 = (cx > bx) - (cx < bx), (cy > by) - (cy < by)
            d += f"L{bx - s1 * r} {by - s2 * r}Q{bx} {by} {bx + e1 * r} {by + e2 * r}"
        (px, py), (qx, qy) = pts[-2], pts[-1]
        ux, uy = (qx > px) - (qx < px), (qy > py) - (qy < py)
        end = (qx - ux * 9, qy - uy * 9) if arrow else (qx, qy)
        self.out.append(f'<path d="{d}L{end[0]} {end[1]}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        self.out.append(f'<circle cx="{pts[0][0]}" cy="{pts[0][1]}" r="5" fill="{self.t["bg"]}" stroke="{c}" stroke-width="2.5"/>')
        if arrow:
            self.out.append(f'<path d="M{qx} {qy}L{qx - ux * 12 + uy * 7} {qy - uy * 12 + ux * 7}L{qx - ux * 12 - uy * 7} {qy - uy * 12 - ux * 7}Z" fill="{c}"/>')

    def save(self, name, label):
        body = "\n".join(self.out)
        (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" '
                                 f'aria-label="{escape(label)}">\n<rect width="{self.w}" height="{self.h}" fill="{self.t["bg"]}"/>\n{body}\n</svg>\n', encoding="utf-8")


def step(theme, lang):
    s, L = Svg(1240, 742, theme), TEXT[lang]
    s.text(30, 42, L["forward"], 24, bold=True, anchor="start")
    x = 1218
    for kind, name in reversed(list(zip(("ours", "blas", "lora", "data"), L["leg"]))):
        x = round(x - sum(15.5 if ord(c) > 0x1100 else 8.2 for c in name), 1)
        s.text(x, 40, name, 16, s.t["sub"], anchor="start")
        s.out.append(f'<rect x="{x - 25}" y="26" width="17" height="17" rx="4" fill="{s.t[kind][0]}" stroke="{s.t[kind][1]}" stroke-width="2"/>')
        x -= 50
    s.wire([(160, 126), (230, 126)])
    s.wire([(460, 126), (530, 126)], s.t["ours"][1]); s.text(494, 113, "e4m3", 15, s.t["sub"])
    s.wire([(760, 126), (830, 126)]); s.text(794, 113, "base", 15, s.t["sub"])
    s.wire([(1070, 126), (1130, 126)])
    s.wire([(95, 168), (95, 270), (230, 270)])
    s.wire([(460, 270), (900, 270), (900, 186)], s.t["lora"][1]); s.text(700, 260, "xA", 16, s.t["sub"])
    s.wire([(760, 352), (1010, 352), (1010, 186)], s.t["lora"][1]); s.text(880, 342, "B", 16, s.t["sub"])
    s.node(30, 84, 130, 84, "data", "x", ["bf16"])
    s.node(230, 66, 230, 120, "ours", L["cast"], [L["cast1"]], "fp8_quant_kernel.py")
    s.node(530, 66, 230, 120, "blas", L["mm"], [L["w"]], "torch._scaled_mm")
    s.node(830, 66, 240, 120, "lora", L["epi"], ["base + s · (xA)Bᵀ"], "torch.addmm")
    s.node(1130, 84, 90, 84, "data", "out", ["bf16"])
    s.node(230, 228, 230, 84, "lora", "lora_A", [L["la"]])
    s.node(530, 310, 230, 84, "lora", "lora_B", [L["lb"]])
    s.text(30, 452, L["backward"], 24, bold=True, anchor="start")
    s.wire([(1130, 536), (1070, 536)])
    s.wire([(830, 536), (760, 536)], s.t["ours"][1]); s.text(796, 523, "e5m2", 15, s.t["sub"])
    s.wire([(530, 536), (362, 536)])
    s.wire([(328, 536), (160, 536)])
    s.wire([(1175, 578), (1175, 678), (760, 678)])
    s.wire([(530, 678), (345, 678), (345, 553)], s.t["lora"][1])
    s.out.append(f'<circle cx="345" cy="536" r="17" fill="{s.t["bg"]}" stroke="{s.t["wire"]}" stroke-width="2.5"/>')
    s.text(345, 544, "+", 24, bold=True)
    s.node(1130, 494, 90, 84, "data", "d out", ["bf16"])
    s.node(830, 476, 240, 120, "ours", L["cast"], [L["same"]], "fp8_quant_kernel.py")
    s.node(530, 476, 230, 120, "blas", L["mm"], [L["wt"]], "torch._scaled_mm")
    s.node(530, 636, 230, 84, "lora", L["grad"], [L["grad1"]])
    s.node(30, 494, 130, 84, "data", "dx", ["bf16"])
    s.save(f"step-{lang}-{theme}.svg", L["forward"] + ", " + L["backward"])


def cast(theme, lang):
    s, L = Svg(1240, 590, theme), TEXT[lang]
    s.text(30, 42, L["inside"], 24, bold=True, anchor="start")
    s.wire([(160, 130), (230, 130)])
    s.wire([(490, 130), (560, 130)], s.t["ours"][1])
    s.wire([(760, 130), (830, 130)], s.t["ours"][1])
    s.wire([(1090, 130), (1130, 130)], s.t["ours"][1])
    s.wire([(95, 172), (95, 232), (960, 232), (960, 190)])
    s.text(528, 260, L["again"], 16, s.t["sub"])
    s.node(30, 88, 130, 84, "data", "x", ["bf16"])
    s.node(230, 70, 260, 120, "ours", L["p1"], [L["p1a"], L["p1b"]])
    s.node(560, 88, 200, 84, "data", "scale", ["FMAX / amax"])
    s.node(830, 70, 260, 120, "ours", L["p2"], [L["p2a"], L["p2b"]])
    s.node(1130, 88, 90, 84, "data", "x8", ["FP8"])
    s.text(30, 330, L["why"], 24, bold=True, anchor="start")
    y = 452
    s.out.append(f'<path d="M150 {y}H1090" stroke="{s.t["ink"]}" stroke-width="2.5"/>')
    for x, name, big in ((190, "6.0", 1), (620, L["tie"], 0), (1050, "6.5", 1)):
        s.out.append(f'<path d="M{x} {y - (12 if big else 8)}V{y + (12 if big else 8)}" stroke="{s.t["ink"]}" stroke-width="{3 if big else 2}"/>')
        s.text(x if big else x - 12, y + 34, name, 20 if big else 16, None if big else s.t["sub"], bool(big), "middle" if big else "end")
    s.out.append(f'<circle cx="668" cy="{y}" r="8" fill="{s.t["blas"][1]}"/>')
    s.text(680, y + 34, L["val"], 17, s.t["blas"][1], True, "start")
    bad, good = s.t["bad"], s.t["ours"][1]
    s.out.append(f'<path d="M668 {y - 12}C668 {y - 34} 620 {y - 34} 620 {y - 16}" fill="none" stroke="{bad}" stroke-width="2.5"/><path d="M620 {y - 11}l-6 -10h12Z" fill="{bad}"/>')
    s.out.append(f'<path d="M612 {y - 18}C560 {y - 62} 250 {y - 62} 196 {y - 24}" fill="none" stroke="{bad}" stroke-width="2.5"/><path d="M190 {y - 16}l3 -13l9 9Z" fill="{bad}"/>')
    s.text(30, y - 78, L["bad"], 17, bad, anchor="start")
    s.out.append(f'<path d="M676 {y - 12}C740 {y - 56} 980 {y - 56} 1044 {y - 22}" fill="none" stroke="{good}" stroke-width="2.5"/><path d="M1050 {y - 15}l-12 -4l9 -9Z" fill="{good}"/>')
    s.text(1210, y + 84, L["good"], 17, good, anchor="end")
    s.text(30, y + 118, L["scale"], 14, s.t["sub"], anchor="start")
    s.save(f"cast-{lang}-{theme}.svg", L["inside"])


def mlp(theme, lang):
    s, L = Svg(1240, 560, theme), TEXT[lang]
    s.text(30, 42, L["mlp"], 24, bold=True, anchor="start")
    x = 1218
    for kind, name in reversed(list(zip(("ours", "blas", "data"), L["leg3"]))):
        x = round(x - sum(15.5 if ord(c) > 0x1100 else 8.2 for c in name), 1)
        s.text(x, 40, name, 16, s.t["sub"], anchor="start")
        s.out.append(f'<rect x="{x - 25}" y="26" width="17" height="17" rx="4" fill="{s.t[kind][0]}" stroke="{s.t[kind][1]}" stroke-width="2"/>')
        x -= 50

    def chip(x, y, w, h, kind, lines, size=16):
        fill, edge = s.t[kind]
        s.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{edge}" stroke-width="2"/>')
        top = y + h / 2 - 22 * (len(lines) - 1) / 2 + 6
        for i, line in enumerate(lines):
            s.text(x + w / 2, top + i * 22, line, size if i == 0 else 15, None if i == 0 else s.t["sub"], bold=i == 0 and len(lines) > 1)

    s.text(30, 92, L["before"], 18, s.t["sub"], anchor="start")
    layer = (("max", "ours"), ("cast", "ours"), ("mm", "blas"), ("drop", "data"), ("A", "data"), ("B", "data"), ("s", "data"), ("add", "data"))
    w, gap, left = 100, 11, 100
    for row, (name, first) in enumerate((("gate", ()), ("up", ()), ("down", (("silu", "data"), ("mul", "data"))))):
        y = 112 + row * 62
        s.text(left - 18, y + 28, name, 17, anchor="end")
        shift = 0 if first else 2
        for i, (op, kind) in enumerate(first + layer):
            chip(left + (i + shift) * (w + gap), y, w, 44, kind, [L["ops"][op]])
    s.text(30, 352, L["after"], 18, s.t["sub"], anchor="start")
    wide, mm = L["wide"], L["ops"]["mm"]
    x, y = 30, 372
    for w, kind, lines in ((96, "ours", (L["ops"]["max"], L["of"])), (212, "ours", wide[0]), (96, "blas", (mm, "gate")), (96, "blas", (mm, "up")), (212, "ours", wide[1]),
                           (188, "ours", wide[2]), (96, "blas", (mm, "down")), (118, "data", wide[3])):
        chip(x, y, w, 116, kind, lines, 17)
        x += w + 9
    s.save(f"mlp-{lang}-{theme}.svg", L["mlp"])


def results(theme, lang):
    s, L = Svg(1240, 540, theme), TEXT[lang]
    grey, green, x0, per_min = s.t["data"][1], s.t["ours"][1], 270, 42

    def bar(x, y, width, color, end=True):
        tip = f"H{x + width - 4:.1f}a4 4 0 0 1 4 4V{y + 20}a4 4 0 0 1 -4 4" if end else f"H{x + width:.1f}V{y + 24}"
        s.out.append(f'<path d="M{x:.1f} {y}{tip}H{x:.1f}Z" fill="{color}"/>')

    def grid(top, bottom, step, count, scale, label):
        for m in range(0, count * step + 1, step):
            s.out.append(f'<path d="M{x0 + m * scale} {top}V{bottom}" stroke="{s.t["wire"]}" stroke-width="1" opacity="{1 if m == 0 else 0.3}"/>')
            s.text(x0 + m * scale, bottom + 24, label.format(m), 15, s.t["sub"])

    s.text(30, 42, L["runs"], 24, bold=True, anchor="start")
    grid(66, 208, 5, 4, per_min, L["mins"])
    for i, (name, sec) in enumerate(zip(L["rows"], RUNS)):
        y, end = 78 + i * 44, x0 + sec / 60 * per_min
        s.text(x0 - 18, y + 18, name, 18, anchor="end", bold=i == 2)
        bar(x0, y, sec / 60 * per_min, grey if i == 0 else green)
        s.text(round(end + 12, 1), y + 19, f"{sec // 60}:{sec % 60:02d}", 18, bold=i == 2, anchor="start")
        if i:
            s.text(round(end + 66, 1), y + 19, L["times"].format(f"{RUNS[0] / sec:.1f}"), 18, s.t["sub"], anchor="start")
    s.text(30, 298, L["one"], 24, bold=True, anchor="start")
    x = x0
    for color, name in zip(s.t["bars"], L["parts"]):
        s.out.append(f'<rect x="{x}" y="318" width="16" height="16" rx="4" fill="{color}"/>')
        s.text(x + 24, 332, name, 17, s.t["sub"], anchor="start")
        x += 60 + sum(17 if ord(c) > 0x1100 else 9 for c in name)
    grid(350, 492, 5, 4, per_min, "{} ms")
    for i, (name, (matmul, rest)) in enumerate(zip(L["kinds"], ONE_MLP)):
        y = 362 + i * 44
        s.text(x0 - 18, y + 18, name, 18, anchor="end", bold=i == 2)
        bar(x0, y, matmul * per_min - 2, s.t["bars"][0], end=False)
        bar(x0 + matmul * per_min, y, rest * per_min, s.t["bars"][1])
        for x, value, ink in ((x0 + matmul * per_min / 2, matmul, s.t["on"][0]), (x0 + (matmul + rest / 2) * per_min, rest, s.t["on"][1])):
            s.text(round(x, 1), y + 18, f"{value:.1f}", 16, ink, bold=True)
        s.text(round(x0 + (matmul + rest) * per_min + 12, 1), y + 19, f"{matmul + rest:.1f} ms", 18, bold=i == 2, anchor="start")
    s.save(f"results-{lang}-{theme}.svg", L["runs"])


if __name__ == "__main__":
    for theme in THEMES:
        for lang in TEXT:
            step(theme, lang)
            cast(theme, lang)
            mlp(theme, lang)
            results(theme, lang)
    print("wrote", ", ".join(sorted(p.name for p in HERE.glob("*.svg"))))
