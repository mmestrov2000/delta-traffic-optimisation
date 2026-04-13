"""
Pygame real-time visualizer for the simulator.

Features:
  - Zoom (mouse wheel) and pan (right- or middle-button drag)
  - Fullscreen toggle (F)
  - Continuous-ratio edge color (any traffic is visibly highlighted)
  - Click an edge or node to inspect it
  - Type-in command bar (press ':' or '/'):
        speed 0.25     — fractional or large speeds, including <1x
        node 86        — select & focus a node
        edge 100 200   — select & focus an edge by (u v)
        goto 86        — pan to a node
        clear          — deselect
        quit
  - Keyboard:
        SPACE   pause / resume
        + / -   speed up / slow down
        LEFT    single-step when paused
        F       fullscreen toggle
        V       toggle vehicle dots
        L       toggle legend
        :  /    open command bar
        ESC/Q   quit (or cancel command)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from .simulator import (
    CLOSURE_END,
    CLOSURE_START,
    FROZEN,
    ON_EDGE,
    SIM_DURATION,
    Simulator,
)


# ---------------------------------------------------------------------------
# Color ramp — continuous, with a clear "any traffic" jump from empty edges
# ---------------------------------------------------------------------------

EMPTY_COL = (45, 48, 58)
RAMP_STOPS = [
    (0.00, (80, 140, 220)),    # light blue (any traffic)
    (0.20, (70, 200, 130)),    # green
    (0.45, (230, 210, 70)),    # yellow
    (0.70, (245, 145, 50)),    # orange
    (1.00, (225, 60, 55)),     # red
]


def _lerp(a, b, t):
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def ramp_color(ratio: float, occ: int = 1) -> Tuple[int, int, int]:
    if occ <= 0:
        return EMPTY_COL
    r = max(0.0, min(1.0, ratio))
    for i in range(len(RAMP_STOPS) - 1):
        a_r, a_c = RAMP_STOPS[i]
        b_r, b_c = RAMP_STOPS[i + 1]
        if r <= b_r:
            span = max(1e-9, b_r - a_r)
            return _lerp(a_c, b_c, (r - a_r) / span)
    return RAMP_STOPS[-1][1]


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

DEFAULT_W = 1400
DEFAULT_H = 900
HUD_W = 320

BG = (18, 20, 26)
HUD_BG = (28, 30, 38)
TEXT = (220, 222, 230)
DIM_TEXT = (140, 144, 152)
NODE_COL = (110, 115, 125)
SIG_NODE_COL = (200, 210, 220)
CLOSED_COL = (75, 75, 80)


# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------


class Visualizer:
    def __init__(self, sim: Simulator) -> None:
        self.sim = sim
        pygame.init()
        pygame.display.set_caption("Delta Task D — Traffic Simulator")
        self.window_w = DEFAULT_W
        self.window_h = DEFAULT_H
        self._fullscreen = False
        self.screen = pygame.display.set_mode(
            (self.window_w, self.window_h), pygame.RESIZABLE
        )
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_big = pygame.font.SysFont("consolas", 18, bold=True)

        # ----- world geometry as numpy arrays -----
        coords = sim.ds.coords
        self.node_ids: List[int] = sorted(coords.xy.keys())
        self.id_to_idx: Dict[int, int] = {nid: i for i, nid in enumerate(self.node_ids)}
        self.world = np.array(
            [coords.xy[nid] for nid in self.node_ids], dtype=np.float64
        )
        self.edge_u_idx = np.array(
            [self.id_to_idx[e.u] for e in sim.g.edges], dtype=np.int32
        )
        self.edge_v_idx = np.array(
            [self.id_to_idx[e.v] for e in sim.g.edges], dtype=np.int32
        )

        # ----- view transform -----
        self._compute_base_scale()
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

        # ----- runtime state -----
        self.paused = False
        self.speed = 8.0
        self._tick_accum = 0.0
        self.show_vehicles = True
        self.show_legend = True

        self.selected_node: Optional[int] = None
        self.selected_edge: Optional[int] = None  # eid

        # command bar (kept for speed command)
        self.cmd_active = False
        self.cmd_buffer = ""
        self.status_msg = ""
        self.status_until = 0

        # HUD input boxes: 'node' or 'edge' or None
        self._focused_input: Optional[str] = None
        self._node_input_buf = ""
        self._edge_input_buf = ""
        self._node_box_rect: Optional[pygame.Rect] = None
        self._edge_box_rect: Optional[pygame.Rect] = None

        # mouse drag state for pan
        self._dragging = False
        self._drag_anchor: Tuple[int, int] = (0, 0)

        # cached projection (refreshed each frame)
        self.screen_xy = np.zeros_like(self.world)
        # cached edge endpoints with right-hand offset (for arrows)
        self._edge_endpoints = None  # (ax, ay, bx, by)

    # ----------------------------- transform -----------------------------

    @property
    def view_w(self) -> int:
        return max(1, self.window_w - HUD_W)

    @property
    def view_h(self) -> int:
        return self.window_h

    def _compute_base_scale(self) -> None:
        xs = self.world[:, 0]
        ys = self.world[:, 1]
        self.minx, self.maxx = float(xs.min()), float(xs.max())
        self.miny, self.maxy = float(ys.min()), float(ys.max())
        margin = 30
        dx = self.maxx - self.minx
        dy = self.maxy - self.miny
        sx = (self.view_w - 2 * margin) / max(dx, 1e-6)
        sy = (self.view_h - 2 * margin) / max(dy, 1e-6)
        self.base_scale = min(sx, sy)
        used_w = dx * self.base_scale
        used_h = dy * self.base_scale
        self.base_ox = (self.view_w - used_w) / 2 - self.minx * self.base_scale
        self.base_oy = (self.view_h - used_h) / 2 + self.maxy * self.base_scale

    def _eff_scale(self) -> float:
        return self.base_scale * self.zoom

    def world_to_screen(self, wx: float, wy: float) -> Tuple[float, float]:
        s = self._eff_scale()
        return (
            wx * s + self.base_ox + self.pan_x,
            -wy * s + self.base_oy + self.pan_y,
        )

    def screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        s = self._eff_scale()
        return (
            (sx - self.base_ox - self.pan_x) / s,
            -(sy - self.base_oy - self.pan_y) / s,
        )

    def _reproject(self) -> None:
        s = self._eff_scale()
        self.screen_xy[:, 0] = self.world[:, 0] * s + self.base_ox + self.pan_x
        self.screen_xy[:, 1] = -self.world[:, 1] * s + self.base_oy + self.pan_y
        # Edge endpoints with right-hand-normal offset (so reverse pair separates)
        ax = self.screen_xy[self.edge_u_idx, 0]
        ay = self.screen_xy[self.edge_u_idx, 1]
        bx = self.screen_xy[self.edge_v_idx, 0]
        by = self.screen_xy[self.edge_v_idx, 1]
        dx = bx - ax
        dy = by - ay
        L = np.hypot(dx, dy)
        L[L == 0] = 1.0
        offset_px = max(1.2, min(3.0, 0.8 + 0.4 * self.zoom))
        nx = -dy / L * offset_px
        ny = dx / L * offset_px
        self._edge_endpoints = (ax + nx, ay + ny, bx + nx, by + ny)

    def zoom_at(self, mx: float, my: float, factor: float) -> None:
        wx, wy = self.screen_to_world(mx, my)
        self.zoom *= factor
        self.zoom = max(0.2, min(60.0, self.zoom))
        new_sx, new_sy = self.world_to_screen(wx, wy)
        self.pan_x += mx - new_sx
        self.pan_y += my - new_sy

    def pan_to_node(self, nid: int) -> None:
        if nid not in self.id_to_idx:
            return
        wx, wy = self.sim.ds.coords.xy[nid]
        cx = self.view_w / 2
        cy = self.view_h / 2
        sx, sy = self.world_to_screen(wx, wy)
        self.pan_x += cx - sx
        self.pan_y += cy - sy

    def focus_on_node(self, nid: int) -> None:
        """Zoom in and center on a node."""
        if nid not in self.id_to_idx:
            return
        wx, wy = self.sim.ds.coords.xy[nid]
        # Anchor zoom at screen center so pan math is simple
        cx, cy = self.view_w / 2, self.view_h / 2
        self.zoom_at(cx, cy, 8.0 / self.zoom)   # jump to zoom=8
        sx, sy = self.world_to_screen(wx, wy)
        self.pan_x += cx - sx
        self.pan_y += cy - sy

    def focus_on_edge(self, eid: int) -> None:
        """Zoom in and center on the midpoint of an edge."""
        e = self.sim.g.edges[eid]
        coords = self.sim.ds.coords.xy
        if e.u not in coords or e.v not in coords:
            return
        wx = (coords[e.u][0] + coords[e.v][0]) / 2
        wy = (coords[e.u][1] + coords[e.v][1]) / 2
        cx, cy = self.view_w / 2, self.view_h / 2
        self.zoom_at(cx, cy, 8.0 / self.zoom)
        sx, sy = self.world_to_screen(wx, wy)
        self.pan_x += cx - sx
        self.pan_y += cy - sy

    # ------------------------------ events -------------------------------

    def _set_status(self, msg: str, ms: int = 1500) -> None:
        self.status_msg = msg
        self.status_until = pygame.time.get_ticks() + ms

    def _handle_events(self) -> bool:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
            if ev.type == pygame.VIDEORESIZE:
                self.window_w, self.window_h = ev.w, ev.h
                self.screen = pygame.display.set_mode(
                    (self.window_w, self.window_h), pygame.RESIZABLE
                )
                self._compute_base_scale()
            if ev.type == pygame.KEYDOWN:
                if self.cmd_active:
                    if not self._handle_cmd_key(ev):
                        return False
                    continue
                if self._focused_input is not None:
                    self._handle_input_key(ev)
                    continue
                if ev.key in (pygame.K_q,):
                    return False
                if ev.key == pygame.K_ESCAPE:
                    return False
                if ev.key == pygame.K_SPACE:
                    self.paused = not self.paused
                if ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.speed = min(512.0, self.speed * 2.0)
                if ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.speed = max(0.0625, self.speed / 2.0)
                if ev.key == pygame.K_LEFT and self.paused:
                    if not self.sim.done:
                        self.sim.step()
                if ev.key == pygame.K_v:
                    self.show_vehicles = not self.show_vehicles
                if ev.key == pygame.K_l:
                    self.show_legend = not self.show_legend
                if ev.key == pygame.K_f:
                    self._toggle_fullscreen()
                # Open command bar: ':' (Shift+;) or '/' or Tab
                if ev.unicode in (':', '/') or ev.key == pygame.K_TAB:
                    self.cmd_active = True
                    self.cmd_buffer = ""
            if ev.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if mx < self.view_w:
                    factor = 1.2 if ev.y > 0 else (1 / 1.2)
                    self.zoom_at(mx, my, factor)
            if ev.type == pygame.MOUSEBUTTONDOWN:
                mx, my = ev.pos
                if mx >= self.view_w:
                    if ev.button == 1:
                        self._click_hud(mx, my)
                    continue
                if ev.button == 1:
                    self._click_select(mx, my)
                elif ev.button in (2, 3):
                    self._dragging = True
                    self._drag_anchor = ev.pos
            if ev.type == pygame.MOUSEBUTTONUP and ev.button in (2, 3):
                self._dragging = False
            if ev.type == pygame.MOUSEMOTION and self._dragging:
                dx = ev.pos[0] - self._drag_anchor[0]
                dy = ev.pos[1] - self._drag_anchor[1]
                self._drag_anchor = ev.pos
                self.pan_x += dx
                self.pan_y += dy
        return True

    def _handle_cmd_key(self, ev) -> bool:
        if ev.key == pygame.K_ESCAPE:
            self.cmd_active = False
            self.cmd_buffer = ""
            return True
        if ev.key == pygame.K_RETURN:
            ok = self._exec_cmd(self.cmd_buffer.strip())
            self.cmd_active = False
            self.cmd_buffer = ""
            return ok
        if ev.key == pygame.K_BACKSPACE:
            self.cmd_buffer = self.cmd_buffer[:-1]
            return True
        ch = ev.unicode
        if ch and ch.isprintable():
            self.cmd_buffer += ch
        return True

    def _exec_cmd(self, line: str) -> bool:
        if not line:
            return True
        parts = line.split()
        cmd = parts[0].lower()
        try:
            if cmd in ("q", "quit", "exit"):
                return False
            if cmd == "speed" and len(parts) >= 2:
                v = float(parts[1])
                if v <= 0:
                    self._set_status("speed must be > 0")
                else:
                    self.speed = v
                    self._set_status(f"speed = {v}x")
                return True
            if cmd == "node" and len(parts) >= 2:
                nid = int(parts[1])
                if nid not in self.id_to_idx:
                    self._set_status(f"no such node {nid}")
                else:
                    self.selected_node = nid
                    self.selected_edge = None
                    self.focus_on_node(nid)
                    self._set_status(f"selected node {nid}")
                return True
            if cmd == "edge" and len(parts) >= 3:
                u = int(parts[1])
                v = int(parts[2])
                eid = self.sim.g.edge_index.get((u, v))
                if eid is None:
                    self._set_status(f"no edge {u}->{v}")
                else:
                    self.selected_edge = eid
                    self.selected_node = None
                    self.focus_on_edge(eid)
                    self._set_status(f"selected edge {u}->{v}")
                return True
            if cmd == "goto" and len(parts) >= 2:
                nid = int(parts[1])
                self.pan_to_node(nid)
                self._set_status(f"goto {nid}")
                return True
            if cmd == "clear":
                self.selected_node = None
                self.selected_edge = None
                return True
            self._set_status(f"unknown: {line}")
        except ValueError:
            self._set_status(f"bad arg: {line}")
        return True

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            self.window_w, self.window_h = info.current_w, info.current_h
            self.screen = pygame.display.set_mode(
                (self.window_w, self.window_h), pygame.FULLSCREEN
            )
        else:
            self.window_w, self.window_h = DEFAULT_W, DEFAULT_H
            self.screen = pygame.display.set_mode(
                (self.window_w, self.window_h), pygame.RESIZABLE
            )
        self._compute_base_scale()

    def _click_select(self, mx: int, my: int) -> None:
        # nearest node within 12 px
        diffs = self.screen_xy - np.array([mx, my])
        dist2 = (diffs * diffs).sum(axis=1)
        node_idx = int(dist2.argmin())
        node_d2 = float(dist2[node_idx])

        # nearest edge: point-segment distance using cached endpoints
        ax, ay, bx, by = self._edge_endpoints
        px, py = mx, my
        dx = bx - ax
        dy = by - ay
        L2 = dx * dx + dy * dy
        L2 = np.where(L2 == 0, 1.0, L2)
        t = ((px - ax) * dx + (py - ay) * dy) / L2
        t = np.clip(t, 0.0, 1.0)
        cx = ax + t * dx
        cy = ay + t * dy
        edge_dists2 = (cx - px) ** 2 + (cy - py) ** 2
        eid = int(edge_dists2.argmin())
        edge_d2 = float(edge_dists2[eid])

        # Hit radius scales with zoom so nodes stay easy to click when zoomed in.
        node_threshold = max(20 * 20, int((12 * max(1.0, self.zoom ** 0.6)) ** 2))
        edge_threshold = 10 * 10
        if node_d2 <= node_threshold and node_d2 <= edge_d2 * 2.0:
            self.selected_node = self.node_ids[node_idx]
            self.selected_edge = None
        elif edge_d2 <= edge_threshold:
            self.selected_edge = eid
            self.selected_node = None
        else:
            self.selected_node = None
            self.selected_edge = None

    def _click_hud(self, mx: int, my: int) -> None:
        """Handle a left-click inside the HUD panel."""
        if self._node_box_rect and self._node_box_rect.collidepoint(mx, my):
            self._focused_input = 'node'
            return
        if self._edge_box_rect and self._edge_box_rect.collidepoint(mx, my):
            self._focused_input = 'edge'
            return
        # Click elsewhere in HUD deselects input focus
        self._focused_input = None

    def _handle_input_key(self, ev) -> None:
        """Route keyboard to the currently focused input box."""
        buf_attr = f"_{self._focused_input}_input_buf"
        buf = getattr(self, buf_attr)
        if ev.key == pygame.K_ESCAPE:
            self._focused_input = None
        elif ev.key == pygame.K_RETURN:
            self._submit_input(self._focused_input, buf)
            self._focused_input = None
        elif ev.key == pygame.K_BACKSPACE:
            setattr(self, buf_attr, buf[:-1])
        elif ev.unicode and ev.unicode.isprintable():
            setattr(self, buf_attr, buf + ev.unicode)

    def _submit_input(self, kind: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        try:
            if kind == 'node':
                nid = int(text)
                if nid not in self.id_to_idx:
                    self._set_status(f"no such node {nid}")
                else:
                    self.selected_node = nid
                    self.selected_edge = None
                    self.focus_on_node(nid)
                    self._set_status(f"node {nid}")
            elif kind == 'edge':
                parts = text.split()
                if len(parts) < 2:
                    self._set_status("edge: need 'u v'")
                    return
                u, v = int(parts[0]), int(parts[1])
                eid = self.sim.g.edge_index.get((u, v))
                if eid is None:
                    self._set_status(f"no edge {u}->{v}")
                else:
                    self.selected_edge = eid
                    self.selected_node = None
                    self.focus_on_edge(eid)
                    self._set_status(f"edge {u}->{v}")
        except ValueError:
            self._set_status(f"bad input: {text}")

    # ------------------------------ drawing ------------------------------

    def _draw_edges(self) -> None:
        sim = self.sim
        cap = sim.capacity
        occ = sim.occupancy
        in_window = CLOSURE_START <= sim.t < CLOSURE_END
        ax, ay, bx, by = self._edge_endpoints
        sel_eid = self.selected_edge
        # Cull edges entirely outside the view window
        view_w = self.view_w
        view_h = self.view_h
        in_view = (
            ((ax >= 0) | (bx >= 0))
            & ((ax <= view_w) | (bx <= view_w))
            & ((ay >= 0) | (by >= 0))
            & ((ay <= view_h) | (by <= view_h))
        )
        screen = self.screen
        for eid in range(len(ax)):
            if not in_view[eid]:
                continue
            o = int(occ[eid])
            c = int(cap[eid])
            ratio = o / c if c > 0 else 0.0
            if in_window and eid in sim.closed_eids:
                col = CLOSED_COL
                width = 1
            else:
                col = ramp_color(ratio, o)
                width = 1 if o == 0 else (2 if ratio < 0.6 else 3)
            a = (float(ax[eid]), float(ay[eid]))
            b = (float(bx[eid]), float(by[eid]))
            pygame.draw.line(screen, col, a, b, width)
            # arrowhead
            adx = b[0] - a[0]
            ady = b[1] - a[1]
            L = math.hypot(adx, ady) or 1.0
            ux, uy = adx / L, ady / L
            head = max(3.0, min(7.0, 2 + self.zoom * 1.4))
            wing = head * 0.55
            hx = b[0] - ux * head
            hy = b[1] - uy * head
            px, py = -uy * wing, ux * wing
            pygame.draw.polygon(
                screen, col,
                [(b[0], b[1]), (hx + px, hy + py), (hx - px, hy - py)],
            )
        if sel_eid is not None:
            a = (float(ax[sel_eid]), float(ay[sel_eid]))
            b = (float(bx[sel_eid]), float(by[sel_eid]))
            pygame.draw.line(screen, (255, 255, 255), a, b, 2)

    def _draw_nodes(self) -> None:
        sim = self.sim
        screen = self.screen
        # Iterate sparingly: numpy lookup but still per-node draw
        radius_sig = max(2, int(2 + self.zoom * 0.4))
        radius_n = 1 if self.zoom < 2.5 else 2
        view_w = self.view_w
        view_h = self.view_h
        for i, nid in enumerate(self.node_ids):
            x = float(self.screen_xy[i, 0])
            y = float(self.screen_xy[i, 1])
            if x < -5 or x > view_w + 5 or y < -5 or y > view_h + 5:
                continue
            if nid in sim.signal_nodes:
                col = self._signal_color(nid)
                pygame.draw.circle(screen, col, (int(x), int(y)), radius_sig)
            else:
                pygame.draw.circle(screen, NODE_COL, (int(x), int(y)), radius_n)
        if self.selected_node is not None:
            i = self.id_to_idx[self.selected_node]
            x, y = float(self.screen_xy[i, 0]), float(self.screen_xy[i, 1])
            pygame.draw.circle(screen, (255, 255, 255), (int(x), int(y)), 9, 1)

    def _signal_color(self, node: int) -> Tuple[int, int, int]:
        sched = self.sim.schedules.get(node)
        if sched is None:
            return SIG_NODE_COL
        tt = (self.sim.t - sched.offset) % sched.cycle
        phase = int(sched.phase_at[tt])
        if phase >= 0:
            return (60, 200, 90)
        return (210, 80, 80)

    def _draw_vehicles(self) -> None:
        if not self.show_vehicles:
            return
        sim = self.sim
        t = sim.t
        ax, ay, bx, by = self._edge_endpoints
        vs = sim.vehicles
        stride = max(1, len(vs) // 4000)
        col_moving = (240, 240, 250)   # white — normal vehicle
        col_frozen = (255, 180, 40)    # amber — frozen on closed edge
        view_w = self.view_w
        view_h = self.view_h
        for i in range(0, len(vs), stride):
            v = vs[i]
            if v.state == FROZEN:
                # Draw at frozen position (progress = fraction when closure hit)
                eid = v.route[v.edge_idx]
                denom = max(1, v.edge_exit_time - v.edge_enter_time + v._frozen_remaining)
                f = max(0.0, min(1.0, (CLOSURE_START - v.edge_enter_time) / max(1, denom)))
                x = float(ax[eid] + (bx[eid] - ax[eid]) * f)
                y = float(ay[eid] + (by[eid] - ay[eid]) * f)
                if 0 <= x < view_w and 0 <= y < view_h:
                    self.screen.set_at((int(x), int(y)), col_frozen)
            elif v.state == ON_EDGE:
                eid = v.route[v.edge_idx]
                denom = max(1, v.edge_exit_time - v.edge_enter_time)
                f = (t - v.edge_enter_time) / denom
                f = max(0.0, min(1.0, f))
                x = float(ax[eid] + (bx[eid] - ax[eid]) * f)
                y = float(ay[eid] + (by[eid] - ay[eid]) * f)
                if 0 <= x < view_w and 0 <= y < view_h:
                    self.screen.set_at((int(x), int(y)), col_moving)

    def _draw_hud(self) -> None:
        sim = self.sim
        s = sim.stats
        x0 = self.view_w
        pygame.draw.rect(self.screen, HUD_BG, (x0, 0, HUD_W, self.window_h))

        def line(text, y, color=TEXT, font=None):
            f = font or self.font
            self.screen.blit(f.render(text, True, color), (x0 + 14, y))

        y = 14
        line("DELTA 2026 — TASK D", y, color=(255, 255, 255), font=self.font_big)
        y += 28
        line(f"sim t = {sim.t:5d} / {SIM_DURATION}", y); y += 18
        sp = f"{self.speed:g}x"
        line(f"speed  {sp}  {'PAUSED' if self.paused else ''}", y, DIM_TEXT); y += 16
        line(f"zoom   {self.zoom:.2f}x", y, DIM_TEXT); y += 20

        # ---- Node input box ----
        y = self._draw_input_box("Node", "node", self._node_input_buf,
                                 x0, y, "_node_box_rect")
        y += 4
        # ---- Edge input box  ----
        y = self._draw_input_box("Edge u v", "edge", self._edge_input_buf,
                                 x0, y, "_edge_box_rect")
        y += 12

        in_closure = CLOSURE_START <= sim.t < CLOSURE_END
        line(
            f"closure: {'ACTIVE' if in_closure else 'inactive'}",
            y,
            (240, 140, 40) if in_closure else DIM_TEXT,
        ); y += 22

        line(f"dispatched : {s.dispatched}", y); y += 16
        line(f"in network : {s.in_network}", y); y += 16
        line(f"arrived    : {s.arrived}", y); y += 16
        line(f"total delay: {s.total_delay}", y); y += 22

        line("top congested edges:", y, DIM_TEXT); y += 16
        # Compute live from current occupancy — avoids stale 60-tick lag
        occ = sim.occupancy
        cap = sim.capacity
        top5 = sorted(
            ((occ[i] / cap[i], i) for i in range(len(occ)) if cap[i] > 0 and occ[i] > 0),
            reverse=True,
        )[:5]
        for r, eid in top5:
            e = sim.g.edges[int(eid)]
            line(f"  {e.u:>4}->{e.v:<4} {r*100:5.1f}%", y, ramp_color(r, 1)); y += 14
        if not top5:
            line("  (none)", y, DIM_TEXT); y += 14

        y += 8
        if self.selected_node is not None:
            self._draw_node_panel(line, y)
        elif self.selected_edge is not None:
            self._draw_edge_panel(line, y)

        if self.show_legend:
            self._draw_legend()

        # bottom help / command line
        bar_y = self.window_h - 22
        if self.cmd_active:
            pygame.draw.rect(self.screen, (10, 12, 18), (0, bar_y - 4, self.view_w, 24))
            self.screen.blit(
                self.font.render(": " + self.cmd_buffer + "_", True, (255, 255, 255)),
                (10, bar_y - 1),
            )
        else:
            help_text = (
                "SPACE pause  +/- speed  : cmd  F fullscreen  V veh  L leg  "
                "wheel zoom  drag pan  click=node/edge"
            )
            self.screen.blit(
                self.font_small.render(help_text, True, DIM_TEXT), (10, bar_y)
            )
        if self.status_msg and pygame.time.get_ticks() < self.status_until:
            self.screen.blit(
                self.font.render(self.status_msg, True, (255, 220, 120)),
                (10, bar_y - 22),
            )

    def _draw_input_box(self, label: str, kind: str, buf: str,
                        x0: int, y: int, rect_attr: str) -> int:
        """Draw a labelled text input box, return new y."""
        focused = self._focused_input == kind
        lbl_surf = self.font_small.render(label + ":", True, DIM_TEXT)
        self.screen.blit(lbl_surf, (x0 + 14, y))
        box_y = y + 14
        box_rect = pygame.Rect(x0 + 14, box_y, HUD_W - 28, 20)
        setattr(self, rect_attr, box_rect)
        border_col = (80, 160, 255) if focused else (70, 75, 90)
        bg_col = (30, 34, 46) if focused else (22, 24, 32)
        pygame.draw.rect(self.screen, bg_col, box_rect, border_radius=3)
        pygame.draw.rect(self.screen, border_col, box_rect, 1, border_radius=3)
        display = buf + ("_" if focused else "")
        txt_surf = self.font.render(display, True, (220, 222, 230))
        # clip text to box
        clip = box_rect.inflate(-4, -4)
        self.screen.set_clip(clip)
        self.screen.blit(txt_surf, (box_rect.x + 4, box_rect.y + 3))
        self.screen.set_clip(None)
        return box_y + 22

    def _draw_node_panel(self, line, y) -> None:
        sim = self.sim
        node = self.selected_node
        line(f"node {node}", y, (255, 255, 255)); y += 18
        in_eids = sim.g.in_edges.get(node, [])
        out_eids = sim.g.out_edges.get(node, [])
        line(f"  in/out: {len(in_eids)}/{len(out_eids)}", y, DIM_TEXT); y += 14
        sched = sim.schedules.get(node)
        if sched is not None:
            tt = (sim.t - sched.offset) % sched.cycle
            ph = int(sched.phase_at[tt])
            line(f"  cycle  {sched.cycle}s  offset {sched.offset}", y, DIM_TEXT); y += 14
            line(f"  phase  {ph if ph >= 0 else 'YELLOW'}", y, DIM_TEXT); y += 14
            for pi, srcs in enumerate(sched.phase_sources):
                marker = ">" if pi == ph else " "
                line(f"  {marker}p{pi} {srcs}", y, DIM_TEXT); y += 13
        q = sim.queues.get(node, {})
        if q:
            line("  queues:", y, DIM_TEXT); y += 14
            for src in sorted(q.keys()):
                line(f"    [{src}] = {len(q[src])}", y, DIM_TEXT); y += 13

    def _draw_edge_panel(self, line, y) -> None:
        sim = self.sim
        eid = self.selected_edge
        e = sim.g.edges[eid]
        o = int(sim.occupancy[eid])
        c = int(sim.capacity[eid])
        line(f"edge {e.u}->{e.v}", y, (255, 255, 255)); y += 18
        line(f"  length {e.length}m  lanes {e.lanes}", y, DIM_TEXT); y += 14
        line(f"  speed  {e.speed} km/h", y, DIM_TEXT); y += 14
        line(f"  fft    {sim.fft[eid]}s", y, DIM_TEXT); y += 14
        line(f"  cap    {c}", y, DIM_TEXT); y += 14
        line(f"  occ    {o}  ({(o/c*100 if c else 0):.1f}%)", y,
             ramp_color(o / c if c else 0, o)); y += 14
        if eid in sim.closed_eids:
            in_w = CLOSURE_START <= sim.t < CLOSURE_END
            line(f"  CLOSED  {'(now)' if in_w else '(scheduled)'}", y,
                 (240, 140, 40)); y += 14

    def _draw_legend(self) -> None:
        x0 = self.view_w
        y = self.window_h - 132
        self.screen.blit(
            self.font.render("occupancy / capacity", True, DIM_TEXT), (x0 + 14, y)
        )
        y += 16
        # gradient strip
        for i in range(220):
            r = i / 219
            col = ramp_color(r, 1)
            pygame.draw.line(self.screen, col, (x0 + 14 + i, y + 4), (x0 + 14 + i, y + 16))
        # empty marker
        pygame.draw.rect(self.screen, EMPTY_COL, (x0 + 14, y + 22, 14, 10))
        self.screen.blit(
            self.font_small.render("empty", True, DIM_TEXT), (x0 + 32, y + 22)
        )
        self.screen.blit(self.font_small.render("0%", True, DIM_TEXT), (x0 + 14, y + 38))
        self.screen.blit(self.font_small.render("100%", True, DIM_TEXT), (x0 + 200, y + 38))

    # ------------------------------- main --------------------------------

    def run(self) -> None:
        running = True
        while running:
            running = self._handle_events()
            if not self.paused and not self.sim.done:
                self._tick_accum += self.speed
                ticks = int(self._tick_accum)
                if ticks > 0:
                    self._tick_accum -= ticks
                    for _ in range(ticks):
                        if self.sim.done:
                            break
                        self.sim.step()
            self._reproject()
            self.screen.fill(BG)
            self._draw_edges()
            self._draw_nodes()
            self._draw_vehicles()
            self._draw_hud()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()
