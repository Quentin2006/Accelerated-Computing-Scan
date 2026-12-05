"""Scaled, additive traces of the scan kernels."""

from itertools import accumulate

from manim import *

INPUT = (3, 1, 7, 0, 4, 1, 6, 3)
FINAL = (3, 4, 11, 11, 15, 16, 22, 25)
BLOCKS = "shown: 2 blocks × 4 threads (real: 256 threads/block)"
FILL = 0.14
FINAL_FILL = 0.34


def point(x, y):
    return x * RIGHT + y * UP


def columns(group):
    return [0.8 + (i - 3.5) * 1.13 + (i // group - 3.5 // group) * 0.25
            - (0.125 if group < 8 else 0) for i in range(8)]


def midpoints(xs, group):
    return [(xs[i] + xs[i + group - 1]) / 2 for i in range(0, len(xs), group)]


def stride_step(values, stride, group):
    return tuple(v + values[i - stride] if i % group >= stride else v
                 for i, v in enumerate(values))


def fade_early(t):
    return smooth(min(1, 2 * t))


def fade_late(t):
    return smooth(max(0, 2 * t - 1))


class Row:
    def __init__(self, scene, label, xs, y, width=1.02, color=BLUE, fs=36):
        self.scene, self.label = scene, label
        self.xs, self.y, self.width, self.color, self.fs = xs, y, width, color, fs
        self.values, self.cells, self.colors, self.fills = {}, {}, {}, {}
        self.name = None

    def anchor(self, i, side=0):
        return point(self.xs[i], self.y + side * 0.34)

    def show_name(self):
        if self.label and self.name is None:
            self.name = self.scene.text(self.label, 24, point(-4.27, self.y),
                                        color=GREY_A, align_right=True)
            assert self.name.get_left()[0] > -7
            self.scene.reveal(self.name)

    def box(self, i, color, fill):
        return RoundedRectangle(width=self.width, height=0.68, corner_radius=0.09,
                                stroke_color=color, stroke_width=2.4,
                                fill_color=color, fill_opacity=fill).move_to(self.anchor(i))

    def slots(self):
        # Empty cells: the destination is on screen before anything lands in it.
        self.show_name()
        for i in range(len(self.xs)):
            if i not in self.cells:
                box = self.box(i, self.color, FILL)
                self.scene.reveal(box)
                self.cells[i] = (box, None)
                self.values[i] = None
                self.colors[i], self.fills[i] = self.color, FILL

    def write(self, values, color=None, lag=0, fill=FILL):
        if not isinstance(values, dict):
            assert len(values) == len(self.xs)
            values = dict(enumerate(values))
        self.show_name()
        changes = []
        color = color or self.color
        for i, value in values.items():
            assert value is not None and value != ""
            old = self.values.get(i)
            style = (color, fill)
            if old == value and (self.colors[i], self.fills[i]) == style:
                continue
            number = Text(str(value), font_size=self.fs).move_to(self.anchor(i)) if old != value else self.cells[i][1]
            if i in self.cells:
                box, previous = self.cells[i]
                if (self.colors[i], self.fills[i]) != style:
                    changes.append(box.animate.set_stroke(color).set_fill(color, opacity=fill))
                else:
                    changes.append(box.animate(rate_func=there_and_back).set_fill(color, opacity=fill + 0.23))
                if old != value:
                    # Dip and swap whole glyphs: no overlapping digits or empty cell.
                    if previous is not None:
                        changes.append(FadeOut(previous, rate_func=lambda t: 0.35 * smooth(2 * t) if t < 0.5 else 1))
                    changes.append(FadeIn(number, rate_func=lambda t: 0 if t < 0.5 else 0.65 + 0.35 * smooth(2 * t - 1)))
            else:
                box = self.box(i, color, fill)
                self.scene.reveal(box, number)
            assert number.width < box.width and number.height < box.height, value
            self.cells[i] = (box, number)
            self.values[i] = value
            self.colors[i], self.fills[i] = style
        if lag and changes:
            self.scene.pending.append(LaggedStart(*changes, lag_ratio=lag))
        else:
            self.scene.pending.extend(changes)

    def clear(self):
        self.scene.hide(*(obj for cell in self.cells.values() for obj in cell if obj is not None))
        if self.name is not None:
            self.scene.hide(self.name)
            self.name = None
        self.cells.clear()
        self.values.clear()
        self.colors.clear()
        self.fills.clear()

    def read(self):
        return tuple(self.values[i] for i in range(len(self.xs)))

    def spans(self, group):
        margin = self.width / 2 + 0.05
        return [(self.xs[i] - margin, self.xs[i + group - 1] + margin)
                for i in range(0, len(self.xs), group)]

    def arrow(self, i, dest, j, color=YELLOW, value=None):
        side = 1 if dest.y > self.y else -1
        arrow = Arrow(self.anchor(i, side), dest.anchor(j, -side), buff=0.045,
                      tip_length=0.14, stroke_width=2.5, color=color)
        value = self.values[i] if value is None else value
        arrow.operand = (value, self.anchor(i), dest.anchor(j), False)
        return arrow

    def copy_arrows(self, dest):
        return [self.arrow(i, dest, i, TEAL) for i in range(len(self.xs))]

    def arc(self, i, j, side=1, angle=None, color=YELLOW):
        direction = 1 if i < j else -1
        arrow = CurvedArrow(self.anchor(i, side) + direction * RIGHT * 0.13,
                             self.anchor(j, side) - direction * RIGHT * 0.13,
                             angle=angle if angle is not None else -side * direction * PI / 2,
                             tip_length=0.15, color=color, stroke_width=2.5)
        arrow.operand = (self.values[i], self.anchor(i), self.anchor(j), False)
        return arrow


def carry_operands(arrows):
    tokens = VGroup()
    for arrow in arrows:
        glyph = Text(str(arrow.operand[0]).split()[-1], font_size=24)
        pill = RoundedRectangle(width=glyph.width + 0.18, height=0.34, corner_radius=0.08,
                                fill_color="#1e1e2e", stroke_color=arrow.get_color(), stroke_width=1.8)
        tokens.add(VGroup(pill, glyph))
    tokens.set_z_index(4)

    def travel(mobs, t):
        progress = max(0, min(1, (t - 0.12) / 0.76))
        opacity = smooth(max(0, min(1, (t - 0.10) / 0.14, (0.90 - t) / 0.18)))
        visible = []
        for token, arrow in zip(mobs, arrows):
            _, start, end, reverse = arrow.operand
            pos = arrow.point_from_proportion(1 - progress if reverse else progress)
            if t < 0.12:
                pos = interpolate(start, pos, t / 0.12)
            elif t > 0.88:
                pos = interpolate(pos, end, (t - 0.88) / 0.12)
            # An operand copied by several threads only splits when the tokens fit.
            width = token.width / 2
            gap = min((max(abs(pos[0] - x) - width - w, abs(pos[1] - y) - 0.34)
                       for x, y, w in visible), default=1)
            alpha = opacity * smooth(max(0, min(1, gap / 0.08)))
            token.move_to(pos).set_opacity(alpha)
            if alpha > 0:
                visible.append((pos[0], pos[1], width))

    return UpdateFromAlphaFunc(tokens, travel, remover=True, rate_func=smooth)


class ScanScene(Scene):
    transition_time = 0.20
    arrow_draw_time = 0.17
    # Every run_time and wait below is in "beats"; pace stretches them to seconds.
    pace = 1.75

    def play(self, *animations, **kwargs):
        if "run_time" in kwargs:
            kwargs["run_time"] *= self.pace
        super().play(*animations, **kwargs)

    def wait(self, duration=1.0, **kwargs):
        super().wait(duration * self.pace, **kwargs)

    def real_wait(self, seconds):
        Scene.wait(self, seconds)

    def text(self, value, size, at, color=WHITE, align_right=False):
        obj = Text(value, font_size=size, color=color).move_to(at)
        if align_right:
            obj.shift(RIGHT * (at[0] - obj.get_right()[0]))
        assert obj.get_left()[0] > -7.08 and obj.get_right()[0] < 7.08, value
        return obj

    def header(self, title, sub=None):
        self.camera.background_color = "#1e1e2e"
        self.pending = []
        self.reveal(self.text(title, 43, point(0, 3.55)))
        if sub:
            self.reveal(self.text(sub, 24, point(0, 3.04), GREY_A))
        self.caption = None
        self.caption_text = None

    def intro(self):
        # Show the input on its own for a second before anything moves.
        self.settle()
        self.real_wait(1.0)

    def reveal(self, *mobs, rate_func=fade_late):
        self.pending.extend(FadeIn(m, shift=UP * 0.07, rate_func=rate_func) for m in mobs)

    def hide(self, *mobs):
        self.pending.extend(FadeOut(m, shift=UP * 0.06, rate_func=fade_early) for m in mobs)

    def settle(self, seconds=None):
        if not self.pending:
            return 0
        seconds = self.transition_time if seconds is None else seconds
        changes, self.pending = self.pending, []
        self.play(AnimationGroup(*changes), run_time=seconds)
        return seconds

    def hold(self, seconds):
        remaining = seconds - self.settle(min(seconds, self.transition_time))
        if remaining >= 1 / 30:
            self.wait(remaining)

    def tags(self, xs, y, values, rate_func=fade_late):
        labels = [self.text(v, 24, point(x, y), GREY_A) for x, v in zip(xs, values)]
        self.reveal(*labels, rate_func=rate_func)
        return labels

    def say(self, caption):
        if caption == self.caption_text:
            return
        if self.caption is not None:
            self.pending.append(FadeOut(self.caption, shift=UP * 0.06,
                                        rate_func=lambda t: smooth(min(1, t / 0.53))))
        self.caption = self.text(caption, 32, point(0, -3.53))
        self.caption_text = caption
        self.pending.append(FadeIn(self.caption, shift=UP * 0.06,
                                   rate_func=lambda t: smooth(max(0, (t - 0.47) / 0.53))))

    def phase(self, caption, arrows=(), seconds=0.53):
        self.say(caption)
        if not arrows:
            self.hold(seconds)
            return
        lead = self.settle()
        self.play(AnimationGroup(*(GrowArrow(a) if isinstance(a, Arrow) else Create(a)
                                   for a in arrows)), run_time=self.arrow_draw_time)
        remaining = seconds - lead - self.arrow_draw_time - 0.26
        if remaining >= 1 / 30:
            self.wait(remaining)
        self.play(AnimationGroup(carry_operands(arrows),
                                 *(FadeOut(a, rate_func=fade_late) for a in arrows)), run_time=0.26)

    def barrier(self, y, spans):
        lines = [DashedLine(point(left, y), point(right, y), dash_length=0.12,
                             color=RED, stroke_width=4) for left, right in spans]
        self.settle()
        self.play(AnimationGroup(*(Create(line, lag_ratio=0.55) for line in lines)), run_time=0.20)
        self.play(AnimationGroup(*(FadeOut(line) for line in lines)), run_time=0.13)

    def scan_register_pairs(self, shared, regs):
        starts = range(0, len(shared.xs), 2)
        regs.slots()
        self.phase("Load first value per thread",
                   [shared.arrow(i, regs, i, TEAL) for i in starts])
        regs.write({i: shared.values[i] for i in starts})
        self.phase("Add next shared value into register",
                   [arrow for i in starts for arrow in
                    (regs.arc(i, i + 1, side=-1), shared.arrow(i + 1, regs, i + 1))])
        regs.write({i + 1: regs.values[i] + shared.values[i + 1] for i in starts})

    def finish(self, row, *other_rows):
        assert row.read() == FINAL
        self.settle()
        for other in other_rows:
            other.clear()
        row.write(row.read(), GREEN, lag=0.08, fill=FINAL_FILL)
        self.say("Inclusive prefix sum")
        self.settle(0.36)
        self.real_wait(2.0)

    def block_totals(self, totals, dest, block_labels, sync_before_write=True):
        # Show the two live totals and summarize the kernel's syncs.
        a, b = totals.read()
        y = totals.y - 0.60
        spans = totals.spans(2)
        caption = "One block scans the block totals"
        self.hide(*block_labels)
        self.say(caption)
        self.barrier(y, spans)
        side = 1 if totals.y < dest.y else -1
        self.phase(caption,
                   [totals.arc(0, 1, side=side, angle=-side * PI / 5)])
        if sync_before_write:
            self.barrier(y, spans)
        totals.write((a, a + b))
        self.hold(0.40)
        self.reveal(*block_labels)
        self.phase(f"Offset kernel: add {a} to block 1",
                   [totals.arrow(0, dest, i) for i in range(4, 8)], seconds=0.67)
        dest.write({i: dest.values[i] + a for i in range(4, 8)})
        self.finish(dest, totals)


class SeqScene(ScanScene):
    pace = 1.5

    def construct(self):
        self.header("seq")
        xs = columns(8)
        src = Row(self, "input", xs, 1.40)
        dst = Row(self, "output", xs, -0.30)
        src.write(INPUT)
        dst.slots()
        self.intro()
        self.phase("Scan left to right", seconds=0.53)
        for i, value in enumerate(INPUT):
            arrows = [src.arrow(i, dst, i)]
            if i:
                arrows.append(dst.arc(i - 1, i, side=-1))
            src.write({i: value}, YELLOW)
            self.phase("Copy first value" if not i else "Add to previous output", arrows, 0.43)
            total = value + dst.values[i - 1] if i else value
            dst.write({i: total})
            self.hold(0.39)
            src.write({i: value})
        self.finish(dst)


class NaiveScene(ScanScene):
    pace = 1.6

    def construct(self):
        self.header("naive")
        xs = columns(8)
        src = Row(self, "global src", xs, 1.91)
        res = Row(self, "registers", xs, 0.21)
        dst = Row(self, "global dst", xs, -1.44)
        src.write(INPUT)
        res.slots()
        dst.slots()
        self.tags(xs, -2.20, [f"t{i}" for i in range(8)])
        self.intro()
        additions = 0
        for j, value in enumerate(INPUT):
            active = range(j, 8)
            first = "Copy first value to every thread"
            self.phase(first if not j else "Active threads add the next value",
                       [src.arrow(j, res, i) for i in active], 0.53)
            res.write({i: (res.values[i] or 0) + value for i in active})
            additions += len(active) if j else 0
            if j < 7:
                self.phase("Finished thread writes its result", [res.arrow(j, dst, j)], 0.53)
            else:
                self.phase("Last thread writes · 28 adds total", [res.arrow(j, dst, j)], 0.53)
            dst.write({j: res.values[j]})
        assert additions == 28
        self.finish(dst, res)


class KoggeStoneScene(ScanScene):
    double = False

    def construct(self):
        self.header("kogge-stone double-buffered" if self.double else "kogge-stone", BLOCKS)
        xs = columns(4)
        centers = midpoints(xs, 4)
        block_labels = self.tags(centers, 2.52, ["block 0", "block 1"])
        src = Row(self, "global src", xs, 1.80)
        dst = Row(self, "global dst", xs, 1.80)
        a = Row(self, "buffer A" if self.double else "shared", xs, 0.45, color=TEAL)
        b = Row(self, "buffer B", xs, -0.95, color=TEAL) if self.double else a
        totals = Row(self, "block totals", centers, -1.93, width=1.24, color=TEAL)
        src.write(INPUT)
        self.intro()
        a.slots()
        self.phase("Load shared buffer A" if self.double else "Load global into shared",
                   src.copy_arrows(a))
        a.write(src.read())
        self.hold(0.53)
        src.clear()
        for stride in (1, 2):
            active = [i for i in range(8) if i % 4 >= stride]
            self.say(f"Stride {stride}: sync")
            self.barrier(-0.23, a.spans(4))
            if self.double:
                names = "A → B" if stride == 1 else "B → A"
                b.slots()
                self.phase(f"Stride {stride}: {names} · read own value", a.copy_arrows(b))
                b.write(a.read())
                self.phase(f"Stride {stride}: {names} · add left",
                           [a.arrow(i - stride, b, i) for i in active])
            else:
                arrows = [a.arc(i - stride, i, side=(-1 if stride == 2 and i % 2 else 1))
                          for i in active]
                self.phase(f"Stride {stride}: read left, add locally", arrows)
                self.say(f"Stride {stride}: sync before write")
                self.barrier(-0.23, a.spans(4))
                self.say(f"Stride {stride}: write shared")
            b.write(stride_step(a.read(), stride, 4))
            self.hold(0.67)
            a, b = b, a
        if b is not a:
            b.clear()
        dst.slots()
        totals.slots()
        self.phase("Both blocks write global results",
                   a.copy_arrows(dst) + [a.arrow(i, totals, k, TEAL) for k, i in enumerate((3, 7))])
        dst.write(a.read())
        totals.write((a.values[3], a.values[7]))
        a.clear()
        self.hold(0.62)
        # The double-buffered scan has no sync between its add and its write.
        self.block_totals(totals, dst, block_labels, sync_before_write=not self.double)


class KoggeStoneDBScene(KoggeStoneScene):
    double = True


class ScanScanAddScene(ScanScene):
    def construct(self):
        self.header("scan-scan-add", "shown: 4 threads/block, 2 lanes/warp (real: 256, 32)")
        xs = columns(2)
        warps, blocks = midpoints(xs, 2), midpoints(xs, 4)
        block_labels = self.tags(blocks, 2.51, ["block 0", "block 1"])
        src = Row(self, "global src", xs, 1.82)
        dest = Row(self, "global dst", xs, 1.82)
        lanes = Row(self, "registers", xs, 0.28)
        warp0 = Row(self, "warp 0\nlanes", [xs[i] for i in (0, 1, 4, 5)], -0.95)
        sums = Row(self, "shared\nwarp sums", warps, -2.14, width=1.24, color=TEAL)
        totals = Row(self, "block totals", blocks, -1.82, width=1.24, color=TEAL)
        src.write(INPUT)
        self.intro()
        lanes.slots()
        self.phase("Load each lane’s value", src.copy_arrows(lanes))
        lanes.write(src.read())
        warp_labels = self.tags(warps, 1.13, ["warp 0", "warp 1"] * 2)
        self.phase("Shuffle and scan within each warp",
                   [lanes.arc(i, i + 1, side=-1) for i in range(0, 8, 2)])
        lanes.write(stride_step(lanes.read(), 1, 2))
        sums.slots()
        self.phase("Last lanes write warp sums",
                   [lanes.arrow(2 * w + 1, sums, w, TEAL) for w in range(4)])
        sums.write(lanes.read()[1::2])
        self.barrier(-2.69, lanes.spans(4))
        warp0.slots()
        self.phase("Warp 0 loads shared warp sums", sums.copy_arrows(warp0))
        warp0.write(sums.read())
        self.phase("Warp 0 shuffle-scans the sums", [warp0.arc(0, 1), warp0.arc(2, 3)])
        warp0.write(stride_step(warp0.read(), 1, 2))
        self.phase("Warp 0 writes sums to shared", warp0.copy_arrows(sums))
        sums.write(warp0.read())
        warp0.clear()
        self.barrier(-2.69, lanes.spans(4))
        offsets = {i: sums.values[i // 2 - 1] for i in (2, 3, 6, 7)}
        self.phase("Add previous warp’s prefix",
                   [sums.arrow(i // 2 - 1, lanes, i) for i in offsets])
        lanes.write({i: lanes.values[i] + offset for i, offset in offsets.items()})
        sums.clear()
        src.clear()
        self.hide(*warp_labels)
        dest.slots()
        totals.slots()
        self.phase("Both blocks write global results",
                   lanes.copy_arrows(dest) + [lanes.arrow(3, totals, 0, TEAL),
                                             lanes.arrow(7, totals, 1, TEAL)])
        dest.write(lanes.read())
        totals.write(lanes.read()[3::4])
        lanes.clear()
        self.hold(0.62)
        self.block_totals(totals, dest, block_labels)


class RegisterTilingScene(ScanScene):
    pace = 1.7

    def strided_copy(self, source, dest, action, tag_y):
        dest.slots()
        for beat, indices in (("first", (0, 1, 4, 5)), ("next", (2, 3, 6, 7))):
            labels = self.tags([source.xs[i] for i in indices], tag_y, ["t0", "t1"] * 2)
            self.phase(f"Coalesced {action}: {beat} pair per block",
                       [source.arrow(i, dest, i, TEAL) for i in indices])
            dest.write({i: source.values[i] for i in indices})
            self.hide(*labels)

    def construct(self):
        self.header("register-tiling", "shown: 2 threads × 2 values/block (real: 256 × 8 = 2048/block)")
        xs = columns(2)
        threads, blocks = midpoints(xs, 2), midpoints(xs, 4)
        block_labels = self.tags(blocks, 2.68, ["block 0", "block 1"])
        src = Row(self, "global src", xs, 1.83)
        shared = Row(self, "shared", xs, 0.56, color=TEAL)
        regs = Row(self, "registers", xs, -0.85)
        thread_sums = Row(self, "thread totals", threads, -2.29, width=1.24, color=TEAL)
        totals = Row(self, "block totals", blocks, 1.83, width=1.24, color=TEAL)
        dest = Row(self, "global dst", xs, -0.85)
        src.write(INPUT)
        self.intro()
        self.strided_copy(src, shared, "load", 2.34)
        spans = shared.spans(4)
        self.barrier(0.02, spans)
        thread_labels = self.tags(threads, -0.13, ["t0", "t1"] * 2)
        self.scan_register_pairs(shared, regs)
        self.settle()  # thread totals appear only after the last registers hold them
        thread_sums.write(regs.read()[1::2])
        self.phase("Shuffle and scan thread totals",
                   [thread_sums.arc(0, 1, side=-1), thread_sums.arc(2, 3, side=-1)])
        scanned = stride_step(thread_sums.read(), 1, 2)
        thread_sums.write(scanned)
        # With two threads in one scaled warp, the warp-sums exchange is a no-op.
        self.barrier(-2.88, spans)
        self.barrier(-2.88, spans)
        src.clear()
        totals.write(scanned[1::2])
        self.phase("Last threads publish block totals", seconds=0.53)
        self.say("Share scanned thread totals")
        self.barrier(-2.88, spans)
        offsets = {i: scanned[i // 2 - 1] for i in (2, 3, 6, 7)}
        caption = "Add prior thread prefix; write shared"
        # Prefixes land and registers become sums before the sums travel to shared.
        self.phase(caption, [thread_sums.arrow(i // 2 - 1, regs, i) for i in offsets], seconds=0.67)
        regs.write({i: regs.values[i] + offset for i, offset in offsets.items()})
        self.phase(caption, regs.copy_arrows(shared), seconds=0.53)
        shared.write(regs.read())
        self.hide(*thread_labels)
        regs.clear()
        thread_sums.clear()
        self.barrier(0.02, spans)
        self.strided_copy(shared, dest, "store", -1.46)
        shared.clear()
        self.hold(0.53)
        self.block_totals(totals, dest, block_labels)


class InterBlockScanScene(ScanScene):
    transition_time = 0.13
    arrow_draw_time = 0.13
    pace = 1.7

    def construct(self):
        self.header("inter-block-scan", "shown: 4 blocks × 2 values (real: 256 × 16 = 4096/block)")
        xs = columns(2)
        centers = midpoints(xs, 2)
        src = Row(self, "global src", xs, 1.56)
        shared = Row(self, "shared", xs, 0.41, color=TEAL)
        local = Row(self, "registers", xs, -0.78)
        partial = Row(self, "partialOps", centers, -1.77, width=1.26, color=TEAL)
        flags = Row(self, "flags", centers, -2.74, width=1.26, color=GREY_B)
        dest = Row(self, "global dst", xs, 1.56)
        counter = Row(self, "counter", [-2.98], 0.09, width=1.26)
        spans = local.spans(2)
        src.write(INPUT)
        counter.write((0,))
        self.intro()
        self.phase("Atomic counter starts at zero", seconds=0.30)
        for bid, block in enumerate((3, 0, 2, 1)):
            # The label fades in over the whole swap, so it changes with the counter.
            self.tags([centers[bid]], 2.29, [f"block {block} → bid {bid}"], rate_func=smooth)
            counter.write((bid + 1,))
            self.phase("Atomic counter assigns tile IDs", seconds=0.50)
        counter.clear()
        self.barrier(src.y - 0.56, spans)
        shared.slots()
        self.phase("Load each block’s tile", src.copy_arrows(shared))
        shared.write(src.read())
        self.barrier(-0.15, spans)
        self.scan_register_pairs(shared, local)
        self.say("Sync within each block")
        # The scaled tile fits in one thread: the block scan has no cross-thread adds.
        for _ in range(3):
            self.barrier(-1.33, spans)
        partial.slots()
        flags.write((0, 0, 0, 0))
        self.phase("Wait on predecessor flags", seconds=0.40)
        self.phase("bid 0 publishes its tile total", [local.arrow(1, partial, 0, TEAL)])
        partial.write({0: local.values[1]})
        self.settle()  # partialOps[bid] is visible before flags[bid] changes
        flags.write({0: 1}, GREEN)
        for bid in range(1, 4):
            self.say("bid 0 sets flag" if bid == 1 else f"bid {bid - 1} publishes and sets flag")
            self.barrier(-1.33, spans[bid - 1:bid])
            prior = partial.values[bid - 1]
            assert flags.values[bid - 1] == 1
            self.phase(f"bid {bid}: flag ready; read {prior}",
                       [partial.arc(bid - 1, bid, side=-1, angle=PI / 4),
                        local.arrow(2 * bid + 1, partial, bid, TEAL)], 0.58)
            partial.write({bid: prior + local.values[2 * bid + 1]})
            self.settle()
            flags.write({bid: 1}, GREEN)
        self.say("bid 3 publishes and sets flag")
        self.barrier(-1.33, spans[3:])
        self.hold(0.13)
        saved = (0,) + partial.read()[:-1]
        partial.clear()
        flags.clear()
        prefixes = Row(self, "prior prefix", centers, partial.y, width=1.26, color=TEAL)
        prefixes.write(saved)
        # Prefixes land in registers, registers become sums, then the sums go to shared.
        caption = "Add each predecessor’s prefix; write shared"
        self.phase(caption, [prefixes.arrow(i // 2, local, i) for i in range(2, 8)])
        local.write({i: local.values[i] + saved[i // 2] for i in range(2, 8)})
        self.phase(caption, local.copy_arrows(shared))
        shared.write(local.read())
        local.clear()
        prefixes.clear()
        self.barrier(-0.15, spans)
        src.clear()
        dest.slots()
        self.phase("Store tiles to global", shared.copy_arrows(dest))
        dest.write(shared.read())
        self.finish(dest, shared)


class CubScene(ScanScene):
    pace = 1.6

    def construct(self):
        self.header("cub", "shown: 4 tiles × 2 values (real: CUB picks tile size)")
        xs = columns(2)
        centers = midpoints(xs, 2)
        self.tags(centers, 2.48, [f"tile {i}" for i in range(4)])
        tiles = Row(self, "tiles", xs, 1.65)
        statuses = Row(self, "status", centers, -0.39, width=1.67, color=TEAL, fs=29)
        tiles.write(INPUT)
        self.intro()
        self.phase("Scan within each tile", [tiles.arc(i, i + 1) for i in range(0, 8, 2)], seconds=1.00)
        tiles.write(stride_step(tiles.read(), 1, 2))
        agg = tiles.read()[1::2]
        incl = tuple(accumulate(agg))
        statuses.slots()
        self.phase("Publish tile status",
                    [tiles.arrow(2 * i + 1, statuses, i, TEAL) for i in range(4)], seconds=1.00)
        statuses.write({0: f"incl {agg[0]}"}, GREEN)
        statuses.write({i: f"agg {agg[i]}" for i in range(1, 4)})
        tiles.write({i: tiles.values[i] for i in (0, 1)}, GREEN)
        self.hold(0.95)
        lookback = f"tile 3 looks back: 5 + 7 + 4 = {incl[2]}"
        # Arrows point at tile 3, the tile that collects the predecessors' values.
        self.phase(lookback,
                   [statuses.arc(i, 3, side=-1, angle=(4 - i) * PI / 12) for i in (2, 1, 0)],
                   seconds=1.95)
        # Tile 3 adds the prefix it just collected to its own values.
        self.phase(lookback, [statuses.arrow(3, tiles, i, value=incl[2]) for i in (6, 7)],
                   seconds=0.95)
        for ready, caption in (((3,), "Tile 3 publishes its inclusive prefix"),
                               ((1, 2), "Tiles 1 and 2 do the same")):
            statuses.write({t: f"incl {incl[t]}" for t in ready}, GREEN)
            tiles.write({i: tiles.values[i] + incl[t - 1]
                         for t in ready for i in (2 * t, 2 * t + 1)}, GREEN)
            self.phase(caption, seconds=1.28)
        self.finish(tiles, statuses)
