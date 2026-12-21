"""AHEOMCross playback. All overlays use the state before the recorded action."""
from functools import lru_cache, partial
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from defmarl.utils.utils import tree_index
from .geometry import BOX_TO_AXIS
from .seeds import _invert


BG, PANEL, ROAD, LAND = "#0c1522", "#172637", "#324251", "#192f34"
WHITE, MUTED, MINT = "#f2f7ff", "#a6bdcf", "#5be3cd"
ALERT, AMBER, ICE = "#ff334a", "#ffbf64", "#a2faff"
REFERENCE, TRAIL = "#c699ff", "#92b7d0"
Z_COLORS = np.array([[36, 122, 255], [180, 150, 234], [240, 62, 69]])


def z_color(fraction):
    value = 2 * np.clip(fraction, 0, 1)
    i = min(int(value), 1)
    return tuple(np.rint(Z_COLORS[i] + (value-i)*(Z_COLORS[i+1]-Z_COLORS[i])).astype(int))


@jax.jit
def contours(speed, horizon, shape, lateral=None):
    """Sample the unit ego gauge and the solver's F=0, including reverse motion."""
    angle = jnp.arange(128) * (2*jnp.pi / 128)
    c, s = jnp.cos(angle), jnp.sin(angle)
    norm = (c**4 + s**4)**.25
    u, v = c/norm, s/norm
    x = _invert(u, speed[..., None]*horizon, shape)
    y = shape.width*v if lateral is None else _invert(v, lateral[..., None], shape, shape.width)
    return (jnp.stack((shape.a*u, shape.b*v), -1),
            jnp.stack((x, jnp.broadcast_to(y, x.shape)), -1))


@partial(jax.jit, static_argnums=0)
def _margins(env, states, actions):
    # The training costs have a discontinuous +1 penalty and saturation.
    # Recover the actual signed margin only once, outside the video loop.
    def frame(state, action):
        raw, result, *_ = env._obstacles(state, env.transform_action(action))
        return jnp.where(result.active, -raw, jnp.inf), result.failed
    return jax.vmap(frame)(states, actions)


def vehicle_geometry(states, offset, size, contour):
    """Rotate local outlines about the geometric centre, not the rear axle."""
    h = states[..., 2:4]
    h = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8)
    rotation = np.stack((h, h[..., ::-1]*[-1, 1]), -2)
    center = states[..., :2] + offset*h
    box = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * size / 2
    arrow = np.array([[-.27, .32], [.28, 0], [-.27, -.32]]) * size / 2
    return (center,) + tuple(center[..., None, :] + path @ rotation
                             for path in (box, contour, arrow))


@lru_cache(None)
def _font(size, style):
    family = "DejaVu Sans Mono" if style == "mono" else "DejaVu Sans"
    prop = font_manager.FontProperties(family=family, weight="bold" if style == "bold" else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


class Replay:
    def __init__(self, env, rollout, dpi=100, reference=None):
        self.scale = dpi/100
        self.width = 1600
        self.r = rollout
        state = rollout.graph.env_states
        self.steps, self.n = state.agent.shape[:2]
        self.cols = min(self.n, 2)
        self.rows = (self.n+1)//2
        self.height = 900 + 330*max(0, self.rows-2)
        self.dt = env.dt
        self.scene = env.get_render_scene_label(tree_index(rollout.graph, 0)).split("Scene: ")[-1]
        self.scene = self.scene.replace("_", " ")
        self.vertices = np.asarray(env.corner_vertices())
        self.zmin, self.zmax = -env.reward_max, -env.reward_min
        self.z = np.asarray(rollout.zs).reshape(self.steps, self.n)
        cfg = env.params
        self.traffic = hasattr(state, "valid")
        self.scripted = getattr(env, "scripted_preview", False)
        if self.scripted:
            from defmarl.env import traffic_rules, traffic_scenes
            self.phases = traffic_rules.PHASES
            self.passing = bool(state.bypass[0])
            self.watch = int(self.passing or (int(state.scene_id[0]) == traffic_scenes.NORMAL
                                              and state.valid[0, 1] and state.obstacle[0, 1, 2] > 0))
        shape = env.aheom_shape
        if self.traffic:
            self.valid = np.asarray(state.valid)
            self.kind = np.asarray(state.kind)
            self.kind_labels = env.kind_labels
            self.walker_kind = env.walker_kind
            sizes = np.asarray(env.sizes)[self.kind][..., None, :]
            shape = shape._replace(length=sizes[..., 0]*BOX_TO_AXIS, width=sizes[..., 1]*BOX_TO_AXIS)
            self.walker_radius = float(env.sizes[self.walker_kind, 0])/2
        else:
            self.valid = np.ones(state.obstacle.shape[:2], dtype=bool)
            sizes = np.asarray(cfg["obst_bb_size"])
        ego, obs = contours(state.obstacle[..., 4], cfg["aheom_horizon"], shape,
                            env.lateral_extension(state))
        self.ego = vehicle_geometry(np.asarray(state.agent), cfg["ego_lr"],
                                    np.asarray(cfg["ego_bb_size"]), np.asarray(ego))
        self.obs = vehicle_geometry(np.asarray(state.obstacle), cfg["obst_lr"], sizes, np.asarray(obs))
        self.goals = np.asarray(state.goal[..., :2])
        # [ego, waypoint, xy]. Older standalone rollouts only have tracking goals.
        self.reference = (self.goals[:, :self.n].swapaxes(0, 1)
                          if reference is None else np.asarray(reference))
        self.margin, self.failed = map(np.asarray, _margins(env, state, rollout.actions))
        self.unsafe = np.asarray(rollout.costs[..., 1]) > 0
        self.real = np.asarray(rollout.costs_real[..., 1:]) >= 1e-6
        self.size = tuple(2*round(d*self.scale/2) for d in (self.width, self.height))
        gradient = np.array([[z_color(i/299) for i in range(300)]], dtype=np.uint8)
        self.gradient = Image.fromarray(gradient).resize(
            (round(300*self.scale), max(1, round(13*self.scale))))
        self.events = []
        for signal in (self.unsafe.any(1), self.real.any((1, 2))):
            changes = np.flatnonzero(np.diff(signal, prepend=False, append=False))
            self.events.append(changes.reshape(-1, 2)/self.steps)

    def _map(self, t, width, height, focus=None):
        """North-up overview or an individual ego view at a fixed metric scale."""
        detail = focus is not None
        ids = [focus] if detail else range(self.n)
        if detail:
            center = self.ego[0][t, focus]
            span = 17.
            if self.scripted and self.valid[t, self.watch]:
                target = self.obs[0][t, self.watch]
                if self.passing:
                    center = .5*(target+self.obs[0][t, 0])
                    span = 34.
                else:
                    delta = target-center
                    center = center + .5*np.clip(delta, -12., 12.)
                    span = 30.
        else:
            # Include even an obstacle that has left the initial 100 m square.
            points = np.vstack((self.obs[2][t, self.valid[t]].reshape(-1, 2), self.ego[0][t],
                                self.goals[t], [[-30, -30], [30, 30]]))
            lo, hi = points.min(0), points.max(0)
            center, span = (lo+hi)/2, (hi-lo).max()+12.
        w, h = round(width*self.scale), round(height*self.scale)
        canvas = Image.new("RGB", (2*w, 2*h), ROAD)
        draw = ImageDraw.Draw(canvas)
        factor = 2*w/span
        unit = lambda x: max(1, round(2*x*self.scale))

        def xy(path):
            return ((np.asarray(path)-center)*[factor, -factor] + [w, h]).ravel().tolist()

        def line(path, color, weight=1, closed=False):
            points = xy(path)
            if closed:
                points += points[:2]
            draw.line(points, fill=color, width=unit(weight), joint="curve")

        far = max(abs(center)) + span + 50
        for corner in self.vertices:
            (x, y), (u, v) = corner[0], corner[-1]
            fx, fy = np.sign(x)*far, np.sign(v)*far
            path = [(fx, y), *corner, (u, fy)]
            draw.polygon(xy([*path, (fx, fy)]), LAND)
            line(path, "#c4dbd6", 1.6)
        radius = abs(self.vertices[0, 0, 0])
        for axis in np.array([[0, 1], [1, 0], [0, -1], [-1, 0]]):
            for d in np.arange(radius, far, 5):
                line([axis*d, axis*(d+2.6)], "#cfb885", 1.4)

        for i in ids:
            route = self.reference[i]
            # Clip the long reference to this viewport, keeping adjacent
            # samples so the line continues all the way to the image edges.
            visible = np.flatnonzero((abs(route[:, 0]-center[0]) <= w/factor + .2) &
                                     (abs(route[:, 1]-center[1]) <= h/factor + .2))
            if visible.size and len(route) > 1:
                line(route[max(0, visible[0]-1):visible[-1]+2], REFERENCE, 2.5 if detail else 2)
            if t:
                line(self.ego[0][max(0, t-60):t+1, i], TRAIL, 1.4)
            for idx, color in ((i, WHITE), (i+self.n, MINT)):
                goal = self.goals[t, idx]
                line([self.r.graph.env_states.agent[t, i, :2], goal], color, .8)
                x, y = xy(goal)
                r = unit(3)
                draw.ellipse((x-r, y-r, x+r, y+r), fill=color)

        for group, indices in ((self.obs, np.flatnonzero(self.valid[t])), (self.ego, ids)):
            obstacle = group is self.obs
            for i in indices:
                box, contour, arrow = (p[t, i] for p in group[1:])
                if obstacle:
                    # Show the velocity-dependent extension even outside the solver gate.
                    draw.polygon(xy(contour), fill="#96663a")
                    fill = "#df953e"
                    if self.traffic:
                        kind = self.kind[t, i]
                        fill = ("#fec565", "#df953e", "#91d479", "#ff9cbf")[kind]
                        if kind == self.walker_kind:
                            cx, cy = xy(group[0][t, i])
                            r = self.walker_radius*factor
                            draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill, BG, unit(1))
                            line(contour, AMBER, 1.4, True)
                            continue
                else:
                    fill = "#3986ed" if self.scripted else z_color(self._fraction(self.z[t, i]))
                draw.polygon(xy(box), fill=fill)
                if not obstacle and self.unsafe[t, i]:
                    # Keep the warning inside the footprint. A centred wide
                    # stroke can extend past the circumscribed contour.
                    band = max(1, round(min(unit(4), .17*factor)))
                    draw.polygon(xy(box), outline=WHITE, width=band+max(1, band//2))
                    draw.polygon(xy(box), outline=ALERT, width=band)
                line(box, BG, 1.4, True)
                line(contour, AMBER if obstacle else ICE, 1.9 if detail else 1.3, True)
                line(arrow, BG if obstacle else WHITE, 2.4)
        return canvas.resize((w, h), Image.Resampling.BILINEAR), span

    def _fraction(self, z):
        return (z-self.zmin)/max(1e-8, self.zmax-self.zmin)

    def frame(self, t):
        image = Image.new("RGB", self.size, BG)
        draw = ImageDraw.Draw(image)
        px = lambda x: round(self.scale*x)

        def text(x, y, msg, size=17, color=WHITE, style="normal", anchor="lm"):
            draw.text((px(x), px(y)), msg, color, font=_font(px(size), style), anchor=anchor)

        def rect(x, y, w, h, color):
            draw.rectangle((px(x), px(y), px(x)+max(1, px(w))-1, px(y)+max(1, px(h))-1), color)

        text(32, 43, "AHEOM", 30, MINT, "bold")
        text(187, 45, self.scene, 18, WHITE, "bold")
        metric = "SCRIPTED EGO" if self.scripted else f"reward {float(self.r.rewards[t]):+.4f}"
        text(1090, 45, metric, 17, AMBER if self.scripted else MUTED, "mono", "rm")
        text(1320, 45, f"step {t:03d} / {self.steps-1:03d}", 18, WHITE, "mono", "rm")
        text(1568, 43, f"{t*self.dt:6.2f} s", 27, WHITE, "mono", "rm")
        for y, label, color, spans in zip((69, 84), ("CBF", "REAL"), (ALERT, AMBER), self.events):
            text(32, y+3, label, 12, MUTED, "bold")
            rect(82, y, 1486, 6, PANEL)
            for start, end in spans:
                rect(82+1486*start, y, max(2, 1486*(end-start)), 6, color)
        rect(82+1486*(t+.5)/self.steps-1, 66, 3, 27, WHITE)
        overview, span = self._map(t, 734, 734)
        image.paste(overview, (px(32), px(100)))
        text(54, 127, f"{self.vertices.shape[1]-1} SEG / CORNER", 15, WHITE, "bold")
        if self.traffic:
            summary = f"Traffic   {self.valid[t].sum()} / {len(self.valid[t])}"
        else:
            speed = self.r.graph.env_states.obstacle[t, 1, 4]
            summary = f"Dynamic   {speed:.2f} m/s"
        text(744, 127, summary, 16, AMBER, "mono", "rm")
        rect(54, 799, 734*10/span, 3, WHITE)
        text(54, 782, "10 m", 14)
        for x, color, label in ((32, ICE, "Ego envelope"), (187, AMBER, "Obstacle envelope"),
                                (383, REFERENCE, "Reference"), (513, TRAIL, "Trail"),
                                (588, WHITE, "Track"), (673, MINT, "Preview")):
            rect(x, 861, 19, 4, color)
            text(x+28, 863, label, 16, MUTED)

        width = 780//self.cols - (8 if self.cols == 2 else 0)
        height = 644 if self.rows == 1 else 314
        for i in range(self.n):
            x, y = 788 + (width+16)*(i % self.cols), 100 + 330*(i//self.cols)
            rect(x, y, width, height, PANEL)
            view, _ = self._map(t, width, height-120, i)
            image.paste(view, (px(x), px(y+45)))
            speed = self.r.graph.env_states.agent[t, i, 4]
            text(x+15, y+23, "BYPASS" if self.scripted and self.passing else f"EGO {i}", 17, WHITE, "bold")
            text(x+width/2, y+23, f"Ego  {speed:.2f} m/s" if self.scripted else f"{speed:.2f} m/s", 16, MUTED, "mono", "mm")
            z = self.z[t, i]
            if self.scripted:
                phase = self.phases[int(self.r.graph.env_states.bypass[t])]
                text(x+width-14, y+23, phase or "Traffic preview", 17, AMBER, "bold", "rm")
            else:
                rect(x+width-117, y+18, 10, 10, z_color(self._fraction(z)))
                text(x+width-14, y+23, f"z {z:5.2f}", 17, WHITE, "mono", "rm")
            obstacle = self.margin[t, i].argmin()
            m = self.margin[t, i, obstacle]
            label = "ISSf-CBF"
            if np.isfinite(m):
                if self.traffic:
                    label = f"CBF / {self.kind_labels[self.kind[t, obstacle]]} {obstacle}"
                else:
                    label = ("CBF / Static", "CBF / Dynamic")[obstacle]
            status = "FAR" if np.isinf(m) else f"{m:+.3f}"
            if self.failed[t, i].any():
                label = "ISSf-CBF"
                status = "FAIL"
            hit, offroad = self.real[t, i]
            physical = " + ".join(s for s, flag in (("HIT", hit), ("OFF", offroad)) if flag) or "CLEAR"
            road = 1 - self.r.costs_real[t, i, 2]
            for j, (title, value, color) in enumerate((
                (label, status, "#ff6574" if self.unsafe[t, i] else MUTED if np.isinf(m) else MINT),
                ("Road α", f"{road:.3f}", AMBER if self.r.costs[t, i, 2] > 0 else WHITE),
                ("Physical", physical, AMBER if hit or offroad else WHITE),
            )):
                cx = x + width*(j+.5)/3
                text(cx, y+height-53, title, 15, MUTED, anchor="mm")
                text(cx, y+height-25, value, 18, color, "bold", "mm")

        y = self.height-132
        if self.scripted:
            st = self.r.graph.env_states
            text(788, y+8, "EGO   /   scripted", 16, ICE, "bold")
            text(788, y+47, f"{st.agent[t, 0, 4]:.2f} m/s", 20, WHITE, "mono")
            if self.valid[t, self.watch]:
                label = self.kind_labels[self.kind[t, self.watch]]
                actor = st.obstacle[t, self.watch]
                text(1010, y+8, f"NPC {self.watch}   /   {label}", 16, AMBER, "bold")
                text(1010, y+47, f"{actor[4]:.2f} m/s", 20, WHITE, "mono")
                text(1010, y+79, f"{actor[5]:+.3f} rad/s", 15, MUTED, "mono")
            text(1250, y+8, "RED OUTLINE", 15, ALERT, "bold")
            text(1250, y+46, "ISSf-CBF alert for ego", 17)
            text(1250, y+79, "No learned policy", 16, MUTED)
            return image
        text(788, y+8, "EGO FILL   /   z", 15, WHITE, "bold")
        image.paste(self.gradient, (px(788), px(y+34)))
        for i in range(3):
            z = self.zmin + (self.zmax-self.zmin)*i/2
            text(788+150*i, y+68, f"{z:g}", 16, MUTED, "mono", ("lm","mm","rm")[i])
        for z in self.z[t]:
            x = 788+round(299*np.clip(self._fraction(z), 0, 1))
            rect(x-1, y+29, 3, 23, WHITE)
        text(1130, y+8, "RED OUTLINE", 15, "#ff6977", "bold")
        text(1130, y+40, "ISSf-CBF margin < 0 or solver failure", 17)
        text(1130, y+71, "FAR = outside range     OFF = off road", 16, MUTED)
        return image


def render_video(env, rollout, video_path, dpi=100, reference=None):
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    replay = Replay(env, rollout, dpi, reference=reference)
    w, h = replay.size
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(1/replay.dt), "-i", "-", "-an", "-vcodec", "libx264",
           "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(video_path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(replay.steps):
            proc.stdin.write(replay.frame(t).tobytes())
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
