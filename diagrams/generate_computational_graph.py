"""Render the implemented clip classifier as a two-page vector PDF (ReportLab)."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white

OUTPUT = Path(__file__).with_name('transformer_clip_computational_graph.pdf')
c = canvas.Canvas(str(OUTPUT), pagesize=A4)
c.setTitle('Transformer clip classifier - computational graph')
c.setAuthor('SED_with_MultiTaskVAE')
INK = HexColor('#20334b')
BLUE = HexColor('#eaf2fc')
GREEN = HexColor('#eaf5ee')
GRAY = HexColor('#f1f3f6')


def text(x, y, value, size=10, bold=False):
    c.setFillColor(INK)
    c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
    c.drawString(x, y, value)


def box(x, y, w, h, lines, fill=BLUE, size=10):
    c.setFillColor(fill)
    c.setStrokeColor(HexColor('#a9b9cb'))
    c.setLineWidth(.7)
    c.roundRect(x, y, w, h, 6, stroke=1, fill=1)
    for i, line in enumerate(lines):
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold' if i == 0 else 'Helvetica', size)
        c.drawCentredString(x+w/2, y+h/2+(len(lines)-1)*6-i*12-3, line)


def arrow(points, dashed=False):
    c.setStrokeColor(INK)
    c.setLineWidth(.9)
    c.setDash(3, 3) if dashed else c.setDash()
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    c.drawPath(path)
    c.setDash()
    x, y = points[-1]
    px, py = points[-2]
    dx, dy = x-px, y-py
    length = (dx*dx+dy*dy)**.5
    ux, uy = dx/length, dy/length
    head = c.beginPath()
    head.moveTo(x, y)
    head.lineTo(x-6*ux+2.5*uy, y-6*uy-2.5*ux)
    head.lineTo(x-6*ux-2.5*uy, y-6*uy+2.5*ux)
    head.close()
    c.setFillColor(INK)
    c.drawPath(head, fill=1, stroke=0)


def heading(title, subtitle, page):
    text(40, 797, title, 19, True)
    text(40, 775, subtitle, 10)
    c.setStrokeColor(HexColor('#cdd5df'))
    c.line(40, 762, 555, 762)
    text(40, 30, 'Default configuration | clip-level multilabel classification | no VAE', 9)
    text(530, 30, f'{page}/2', 9)


heading('Transformer clip classifier', 'Overall graph - tensor shapes include batch dimension B.', 1)
steps = [
    (706, ['Log-mel input', 'X: B x T x 128']),
    (646, ['Linear projection', '128 -> 128']),
    (586, ['Add sinusoidal positional encoding', 'Zero padded positions']),
    (526, ['Transformer block x 2', 'Non-causal; detailed on page 2']),
    (466, ['Final layer normalization', 'H: B x T x 128']),
    (406, ['Class relevance scores', 's[t,c] = dot(h[t], q[c]) / sqrt(128)']),
    (346, ['Masked softmax over TIME for each class', 'Attention A: B x T x 10']),
    (286, ['Class-specific weighted feature sums', 'v[c] = sum over t of a[t,c] h[t]']),
    (216, ['Ten independent binary classifiers', 'z[c] = dot(w[c], v[c]) + b[c]', 'Logits: B x 10']),
]
for y, lines in steps:
    box(50, y, 310, 48 if len(lines) == 3 else 40, lines,
        GREEN if y in (406,346,286,216) else BLUE, size=9.5)
for (top, _), (bottom, lines) in zip(steps, steps[1:]):
    arrow([(205, top), (205, bottom + (48 if len(lines) == 3 else 40))])
box(390, 399, 165, 54, ['Learned class queries', 'q[c]: 128 parameters', '10 queries; Q: 10 x 128'], GRAY, 9)
arrow([(390,426),(360,426)])
box(390, 516, 165, 55, ['Valid-frame mask', 'B x T; padding excluded', 'Dashed arrows: mask'], GRAY, 9)
arrow([(390,544),(360,544)], True)
arrow([(555,542),(572,542),(572,366),(360,366)], True)
arrow([(390,554),(378,554),(378,606),(360,606)], True)
arrow([(50,486),(31,486),(31,306),(50,306)])
text(390, 305, 'Per-class pooling:', 10, True)
text(390, 287, 'V: B x 10 x 128', 10)
text(390, 266, 'Each class attends to', 9)
text(390, 252, 'different time steps.', 9)
box(50, 115, 230, 62, ['TRAINING / VALIDATION LOSS', 'BCE from logits: sum over classes', 'then mean over clips in the batch'], BLUE, 9)
box(315, 115, 240, 62, ['INFERENCE / VALIDATION DECISIONS', 'Independent sigmoid p[c] = sigmoid(z[c])', 'Present if p[c] >= threshold'], GREEN, 9)
arrow([(160,216),(160,177)])
arrow([(300,216),(300,195),(435,195),(435,177)])
text(50, 94, 'BCE also receives ten clip-presence labels per example.', 9)
text(50, 77, 'Threshold defaults to 0.5 and is configurable; it does not affect BCE.', 9)
text(50, 60, 'Attention softmax normalizes time weights, not event-class probabilities.', 9)
c.showPage()

heading('Inside each Transformer block', 'Two blocks with separate parameters; each preserves B x T x 128.', 2)
nodes = [
    (706,40,['Block input X', 'B x T x 128']),
    (646,40,['Layer normalization', 'Pre-normalization']),
    (566,60,['Multi-head self-attention', '4 heads; 32 dimensions per head', 'Non-causal; attention dropout 0.1']),
    (506,40,['Dropout 0.1', 'Training only']),
    (446,40,['Residual addition', 'U = X + attention output']),
    (386,40,['Layer normalization', 'Pre-normalization']),
    (286,80,['Feedforward network', 'Linear 128 -> 512', 'GELU; dropout 0.1', 'Linear 512 -> 128']),
    (226,40,['Dropout 0.1', 'Training only']),
    (166,40,['Residual addition', 'Y = U + feedforward output']),
    (106,40,['Zero padded positions', 'Block output: B x T x 128']),
]
for y,h,lines in nodes:
    box(145,y,305,h,lines,BLUE,10)
for (top,_,_), (bottom,h,_) in zip(nodes,nodes[1:]):
    arrow([(297.5,top),(297.5,bottom+h)])
arrow([(145,726),(90,726),(90,466),(145,466)])
text(58,590,'X',10,True)
arrow([(145,466),(110,466),(110,186),(145,186)])
text(80,330,'U',10,True)
text(465,615,'Padding',9,True)
text(465,601,'mask',9)
arrow([(465,590),(450,590)],True)
text(145,79,'Trainable: projection, Transformer weights, queries, classifiers.',9)
text(145,63,'Fixed: sinusoidal positions and the valid-frame mask.',9)
c.save()
print(OUTPUT)
