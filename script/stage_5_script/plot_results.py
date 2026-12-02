"""Regenerate the figures in the report from saved runs (no model retraining)."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


INK, MUTED, GRID = "#202C38", "#405369", "#D9E1E7"
BLUE, TEAL, ORANGE = "#235789", "#138071", "#B25823"
TOPICS = ["#24689B", "#D9781C", "#54834B", "#9B4885", "#77749D", "#AC553C", "#278B88"]
WIDTH = 464


def label(c, x, y, text, size=9, color=INK, bold=False, align="left"):
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, text)


def stroke(c, x0, y0, x1, y1, color, width=1, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(dash)
    c.line(x0, y0, x1, y1)
    c.setDash([])


def figure(path, height, paint):
    buffer = io.BytesIO()
    drawing = canvas.Canvas(buffer, pagesize=(WIDTH, height))
    drawing.setFillColorRGB(1, 1, 1)
    drawing.rect(0, 0, WIDTH, height, stroke=0, fill=1)
    paint(drawing)
    drawing.showPage()
    drawing.save()
    doc = pdfium.PdfDocument(buffer.getvalue())
    page = doc[0]
    page.render(scale=3).to_pil().convert("RGB").save(path, dpi=(216, 216))
    page.close()
    doc.close()


def arrow(c, start, end):
    x0, y0 = start
    x1, y1 = end
    stroke(c, x0, y0, x1, y1, MUTED)
    ux, uy = (x1 - x0, y1 - y0) / np.hypot(x1 - x0, y1 - y0)
    for sign in (-1, 1):
        stroke(c, x1, y1, x1 - 4 * ux + sign * 2.3 * uy, y1 - 4 * uy - sign * 2.3 * ux, MUTED)


def architecture(c):
    def box(x, w, name, formula, shape, fill):
        c.setFillColor(HexColor(fill))
        c.setStrokeColor(HexColor("#9DACB9"))
        c.setLineWidth(0.7)
        c.roundRect(x, 12, w, 50, 4, fill=1)
        for y, text, size, bold in [(48, name, 9.6, True), (33, formula, 9.2, False), (20, shape, 8.6, False)]:
            label(c, x + w / 2, y, text, size, bold=bold, align="center")
    box(1, 92, "Node features", "X", "N x F", "#F6F8FA")
    box(115, 153, "Graph convolution 1", "H = ReLU(S X W0 + b0)", "N x 16 embedding", "#EDF4F8")
    box(291, 172, "Graph convolution 2", "Z = S Dropout(H) W1 + b1", "N x C topic logits", "#EDF6F3")
    arrow(c, (94, 37), (112, 37))
    arrow(c, (269, 37), (288, 37))
    label(c, 284, 91, "Normalized citation matrix S", 9.5, MUTED, True, "center")
    stroke(c, 192, 82, 377, 82, MUTED, 0.8)
    arrow(c, (192, 82), (192, 64))
    arrow(c, (377, 82), (377, 64))


def convergence(c, results, config):
    series = [("gcn16", "GCN, 16", BLUE, ()), ("gcn32", "GCN, 32", TEAL, (4, 2)),
              ("mlp16", "MLP, 16", ORANGE, (1.5, 2))]
    datasets = ["cora", "citeseer", "pubmed"]
    histories = {}
    for name in datasets:
        for variant, *_ in series:
            logs = []
            for seed in config["model_seeds"]:
                with (results / name / variant / str(seed) / "history.csv").open() as stream:
                    logs.append([float(row["training_cross_entropy"]) for row in csv.DictReader(stream)])
            histories[name, variant] = np.mean(logs, axis=0)
    ceiling = max(2.0, np.ceil(2 * max(max(a) for a in histories.values())) / 2)
    epochs = config["epochs"]
    bottom, height = 37, 85
    left_margin, right_margin, panel_gap = 32, 18, 22
    plot_width = (WIDTH - left_margin - right_margin - panel_gap * (len(datasets) - 1)) / len(datasets)
    for i, name in enumerate(datasets):
        left = left_margin + i * (plot_width + panel_gap)
        label(c, left + plot_width / 2, 132, ["Cora", "Citeseer", "Pubmed"][i], 10.2, bold=True, align="center")
        for tick in np.arange(0, ceiling + 0.05, 0.5):
            y = bottom + height * tick / ceiling
            stroke(c, left, y, left + plot_width, y, GRID, 0.55)
            if i == 0:
                label(c, left - 4, y - 3, f"{tick:g}", 7.7, MUTED, align="right")
        stroke(c, left, bottom, left, bottom + height, MUTED, 0.7)
        stroke(c, left, bottom, left + plot_width, bottom, MUTED, 0.7)
        for tick in (1, epochs // 2, epochs):
            x = left + (tick - 1) * plot_width / (epochs - 1)
            stroke(c, x, bottom, x, bottom - 3, MUTED, 0.6)
            label(c, x, bottom - 12, str(tick), 7.7, MUTED, align="center")
        for variant, _, color, dash in series:
            line = c.beginPath()
            for e, value in enumerate(histories[name, variant]):
                x = left + plot_width * e / (epochs - 1)
                y = bottom + height * value / ceiling
                (line.moveTo if e == 0 else line.lineTo)(x, y)
            c.setStrokeColor(HexColor(color)); c.setLineWidth(1.15); c.setDash(dash)
            c.drawPath(line, stroke=1); c.setDash([])
    c.saveState(); c.translate(7, bottom + height/2); c.rotate(90)
    label(c, 0, 0, "Cross-entropy", 8.5, MUTED, align="center"); c.restoreState()
    label(c, WIDTH/2, 13, "Training epoch", 8.5, MUTED, align="center")
    for i, (_, name, color, dash) in enumerate(series):
        x = 100 + i * 100
        stroke(c, x, 3.8, x + 20, 3.8, color, 1.5, dash)
        label(c, x + 24, 1, name, 8.4)


def embedding_chart(c, results, seed):
    folder = results / "cora"
    classes = json.loads((folder / "dataset.json").read_text())["classes"]
    with np.load(folder / "gcn16" / str(seed) / "embeddings.npz", allow_pickle=False) as raw:
        h = raw["embeddings"].astype(np.float64)
        ids = raw["node_ids"]
    split = np.genfromtxt(folder / "split.csv", names=True, delimiter=",", encoding="utf-8", dtype=None)
    if not np.array_equal(ids, split["node_id"]):
        raise ValueError("Embedding node order differs from the split file")
    train, test = split["partition"] == "train", split["partition"] == "test"
    center = h[train].mean(axis=0)
    _, s, vt = np.linalg.svd(h[train] - center, full_matrices=False)
    axes = vt[:2].copy()
    for direction in axes:
        if direction[np.argmax(abs(direction))] < 0:
            direction *= -1
    coords = (h[test] - center) @ axes.T
    variance = 100 * s[:2]**2 / (s**2).sum()
    low, high = coords.min(axis=0), coords.max(axis=0)
    pad = .035 * (high - low)
    low -= pad; high += pad
    left, bottom, width, height = 37, 23, 250, 102
    scaled = (coords - low) / (high - low) * [width, height] + [left, bottom]
    for axis, length in [(0, width), (1, height)]:
        target_step = (high[axis] - low[axis]) / 5
        scale = 10 ** np.floor(np.log10(target_step))
        step = min((scale * n for n in (1, 2, 2.5, 5, 10)), key=lambda value: abs(value - target_step))
        for tick in np.arange(np.ceil(low[axis] / step) * step, high[axis] + 1e-9, step):
            tick = 0.0 if abs(tick) < step * 1e-8 else tick
            offset = length * (tick - low[axis]) / (high[axis] - low[axis])
            if axis == 0:
                x = left + offset; stroke(c, x, bottom, x, bottom + height, GRID, .45)
                label(c, x, bottom - 9, f"{tick:g}", 7.3, MUTED, align="center")
            else:
                y = bottom + offset; stroke(c, left, y, left + width, y, GRID, .45)
                label(c, left - 3, y - 2.5, f"{tick:g}", 7.3, MUTED, align="right")
    rng = np.random.default_rng(170)
    for row in rng.permutation(len(coords)):
        c.setFillColor(HexColor(TOPICS[split["class_index"][test][row]])); c.setFillAlpha(.60)
        c.circle(*scaled[row], 1.28, stroke=0, fill=1)
    c.setFillAlpha(1)
    label(c, left + width/2, 2, f"PC1 ({variance[0]:.1f}%)", 8.3, MUTED, align="center")
    c.saveState(); c.translate(10, bottom + height/2); c.rotate(90)
    label(c, 0, 0, f"PC2 ({variance[1]:.1f}%)", 8.3, MUTED, align="center"); c.restoreState()
    label(c, 312, 116, "Cora paper topic", 9.3, bold=True)
    for i, topic in enumerate(classes):
        y = 101 - i * 13
        c.setFillColor(HexColor(TOPICS[i])); c.circle(316, y + 2.8, 2.7, fill=1, stroke=0)
        label(c, 326, y, topic.replace("_", " "), 8.7)


def citeseer_word_curves(c, source):
    totals = {(group, model): np.zeros(150) for group in ("original", "fresh")
              for model in ("baseline", "expanded")}
    counts = {key: np.zeros(150, dtype=int) for key in totals}
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key, i = (row["group"], row["model"]), int(row["epoch"]) - 1
            totals[key][i] += float(row["train_cross_entropy"])
            counts[key][i] += 1
    if any(np.any(n != 10) for n in counts.values()):
        raise ValueError("Expected ten loss observations at every epoch in each group")
    means = {key: totals[key] / counts[key] for key in totals}
    ymax = max(2.0, np.ceil(max(x.max() for x in means.values()) * 2) / 2)
    bottom, height, width = 43, 94, 172
    for group, left, title in (("original", 43, "Original splits (170-179)"),
                               ("fresh", 271, "Fresh splits (210-219)")):
        label(c, left + width / 2, bottom + height + 9, title, 10, bold=True, align="center")
        for yvalue in np.linspace(0, ymax, 5):
            y = bottom + height * yvalue / ymax
            stroke(c, left, y, left + width, y, GRID, 0.55)
            label(c, left - 4, y - 2.5, f"{yvalue:g}", 7.5, MUTED, align="right")
        for epoch in (1, 50, 100, 150):
            x = left + width * (epoch - 1) / 149
            label(c, x, bottom - 11, str(epoch), 8, MUTED, align="center")
        for model, color, dash in (("baseline", BLUE, ()), ("expanded", TEAL, (4, 2))):
            curve = c.beginPath()
            for epoch, loss in enumerate(means[group, model]):
                x, y = left + width * epoch / 149, bottom + height * loss / ymax
                (curve.moveTo if epoch == 0 else curve.lineTo)(x, y)
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(1.55)
            c.setDash(dash)
            c.drawPath(curve)
            c.setDash([])
    c.saveState()
    c.translate(10, bottom + height / 2)
    c.rotate(90)
    label(c, 0, 0, "Mean training cross-entropy", 8.4, MUTED, align="center")
    c.restoreState()
    label(c, WIDTH / 2, 19, "Training epoch", 8.5, MUTED, align="center")
    for left, title, color, dash in ((116, "Original inputs", BLUE, ()), (238, "Expanded inputs", TEAL, (4, 2))):
        stroke(c, left, 6, left + 20, 6, color, 1.55, dash)
        label(c, left + 24, 3, title, 8.5)


def citeseer_pretraining_curves(c, directory):
    with (directory / "pretraining_curve.csv").open(encoding="utf-8", newline="") as stream:
        pretrain = [float(r["unlabeled_loss"]) for r in csv.DictReader(stream)]
    means = {name: np.zeros(150) for name in ("baseline", "pretrained_gcn32")}
    counts = {name: np.zeros(150, dtype=int) for name in means}
    with (directory / "training_curve.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["group"] == "original":
                name, pos = row["model"], int(row["epoch"]) - 1
                means[name][pos] += float(row["train_cross_entropy"])
                counts[name][pos] += 1
    if any(np.any(count != 10) for count in counts.values()):
        raise ValueError("An original-split supervised learning curve is missing")
    panels = ((36, "Unlabeled encoder loss", 0.8, [(pretrain, BLUE, ())]),
              (267, "Mean supervised cross-entropy", 2.0,
               [(means["baseline"] / counts["baseline"], BLUE, ()),
                (means["pretrained_gcn32"] / counts["pretrained_gcn32"], TEAL, (4, 2))]))
    width, bottom, height = 176, 40, 81
    for left, name, nominal_max, series in panels:
        maximum = max(nominal_max, max(max(v) for v, _, _ in series))
        n = len(series[0][0])
        label(c, left + width / 2, 131, name, 10, bold=True, align="center")
        for tick in np.linspace(0, maximum, 5):
            y = bottom + height * tick / maximum
            stroke(c, left, y, left + width, y, GRID, 0.5)
            label(c, left - 4, y - 2.5, f"{tick:.2g}", 7.5, MUTED, align="right")
        for epoch in (1, n // 2, n):
            label(c, left + width * (epoch - 1) / (n - 1), bottom - 11, str(epoch), 8, MUTED, align="center")
        for values, color, dash in series:
            path = c.beginPath()
            path.moveTo(left, bottom + height * values[0] / maximum)
            for i in range(1, n):
                path.lineTo(left + width * i / (n - 1), bottom + height * values[i] / maximum)
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(1.5)
            c.setDash(dash)
            c.drawPath(path)
            c.setDash([])
    label(c, WIDTH / 2, 16, "Epoch", 8.5, MUTED, align="center")
    for left, name, color, dash in ((114, "Original GCN-32", BLUE, ()), (241, "Pretrained inputs", TEAL, (4, 2))):
        stroke(c, left, 5.5, left + 18, 5.5, color, 1.5, dash)
        label(c, left + 22, 2.5, name, 8.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    config = json.loads((args.results / "settings.json").read_text())
    figure(args.output / "architecture.png", 102, architecture)
    figure(args.output / "convergence.png", 145, lambda c: convergence(c, args.results, config))
    figure(args.output / "cora_embeddings.png", 132, lambda c: embedding_chart(c, args.results, config["model_seeds"][0]))
    feature_logs = args.results / "citeseer_word_expansion" / "evaluation" / "training_curve.csv"
    if feature_logs.is_file():
        figure(args.output / "citeseer_word_expansion.png", 162, lambda c: citeseer_word_curves(c, feature_logs))
    pretraining = args.results / "citeseer_pretraining"
    if (pretraining / "pretraining_curve.csv").is_file():
        figure(args.output / "citeseer_pretraining.png", 146, lambda c: citeseer_pretraining_curves(c, pretraining))


if __name__ == "__main__":
    main()
