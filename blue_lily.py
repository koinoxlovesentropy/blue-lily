#!/usr/bin/env python3
"""Blue lily: it only blooms in daylight.

A 15.8 s seamless loop (9:16, 1080x1920, 60 fps). Python, numpy and GLSL through moderngl,
no 3D engine and no image files. Every frame is computed from its time alone.

  1. Strike  - an arc of golden light falls through the night and lights the sun.
  2. Morning - the tallest lily opens first, then the light rolls over the meadow and the field opens.
  3. Noon    - the sun stands behind the flower and gold runs through its veins.
  4. Dusk    - the lilies close and breathe out their gold, which winds itself into the arc.

  python blue_lily.py                                # live preview, space restarts, esc quits
  python blue_lily.py --snap 0,1.2,7.4 --out snaps
  python blue_lily.py --video blue_lily.mp4          # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import moderngl
import numpy as np
import pygame

W, H, FPS = 1080, 1920, 60
FRAMES = 948                                    # 15.80 s, 20 beats at 76 BPM

# The motion was drawn on a slower clock, 18 beats at 66 BPM. moments() bends it to the length above.
# Every time below is in seconds on the slower clock.
T_END = 982 / FPS                               # 16.37 s
BEAT = T_END / 18
T_HIT = .36                                     # the arc strikes the horizon
BEATS = tuple(T_HIT + (4 + 2 * k) * BEAT for k in range(3))   # 4.00 meadow, 5.81 wind, 7.63 sun behind the flower
WAKE, SLEEP = .78, 11.55                        # the main lily opens and closes
DUSK = 10.55                                    # the light starts to leave the meadow
LILIES = 210                                    # in the meadow, besides the main one
HERO_GRAINS = 80000
GRASS = 130000

EYE_Y, DIST, TAN, SHIFT = .95, 2.8, .36, -.12   # camera height, distance, field of view, horizon
FAR = 45.                                       # the crest of the meadow
SCALE = .068                                    # size of the main flower
SPOT = np.array([-.296, .963, -.3])             # where the arc strikes the horizon
DISC = .043                                     # radius of the sun


def moments():
    """the moment on the slower clock that each frame shows, smooth and with the big events on the beat"""
    b = FRAMES / FPS / 20                       # the bars start at .36, 3.52, 6.68, 9.84 and 13.00
    x = np.array([0, T_HIT, *(T_HIT + k * b for k in (4, 6, 8, 12)), FRAMES / FPS])
    y = np.array([0, T_HIT, *BEATS, DUSK, T_END])
    m, h = np.diff(y) / np.diff(x), np.diff(x)
    g = np.array([1., *(2 / (1 / m[1:] + 1 / m[:-1])), 1.])
    t = np.arange(FRAMES) / FPS
    i = np.searchsorted(x, t, "right") - 1
    u = (t - x[i]) / h[i]
    return (y[i] * (1 + 2 * u) * (1 - u) ** 2 + h[i] * g[i] * u * (1 - u) ** 2
            + y[i + 1] * u * u * (3 - 2 * u) - h[i] * g[i + 1] * u * u * (1 - u))


# --------------------------------------------------------------- light, motion and layout
def ease(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def sun(t):
    x = -.10 + .0171 * (t - T_HIT)
    y = curve(t, (.3, -.045), (1.2, -.018), (4, .046),
              (7.63, .134), (10.9, .040), (12.2, -.052))
    return x, y


def sunlight(depth):
    far = np.log(depth / DIST) / np.log(FAR / DIST)
    comes = BEATS[0] + 1.5 * (1 - far)
    leaves = DUSK + 1.0 * far
    return comes, leaves


def arc(t):
    turn = np.radians([curve(x, *SWING) for x in t])
    k = ease(-.35, .30, t)
    size = .27 + .83 * k
    hit = math.radians(-60)
    x = (SPOT[0] - 1.1 * math.cos(hit)) * k
    top = SPOT[1] - 1.1 * math.sin(hit)
    y = 1.47 + (top - 1.47) * k
    z = .1 * np.sin(turn + 1) * (1 - k) + SPOT[2] * k
    return np.stack([x + size * np.cos(turn),
                     y + size * np.sin(turn), z], -1)


def meadow(g, count):
    lilies = []
    while len(lilies) < count:
        depth = 4.6 * (FAR / 4.6) ** g.random()
        x = g.uniform(-1, 1) * (.22 * depth + .2)
        size = g.uniform(.40, .56)
        gap = .40 + .010 * depth
        if all(math.hypot(x - q[0], depth - q[1]) > gap
               for q in lilies):
            lilies.append((x, depth, size))
    return sorted(lilies, key=lambda q: q[1])


SWING = ((-5, 1020), (-1.1, 226), (-.85, 185), (-.62, 148), (-.4, 85), (-.2, 20), (0, -20), (.1, -32),
         (T_HIT, -60), (.62, -76), (1.3, -84))          # seconds from the start of the loop, degrees


# --------------------------------------------------------------- small helpers
def curve(t, *kv):
    """smooth curve through (time, value) keys that never overshoots (monotone Hermite)"""
    x, y = np.array(kv, float).T
    if not x[0] < t < x[-1]:
        return float(y[0 if t <= x[0] else -1])
    h = np.diff(x)
    d = np.diff(y) / h
    p = np.maximum(d[:-1] * d[1:], 0)
    q = d[:-1] + d[1:] + (p == 0)
    m = np.zeros(len(x))
    m[1:-1] = 2 * p / q
    i = np.searchsorted(x, t, "right") - 1
    s = (t - x[i]) / h[i]
    u, v = m[i] * h[i], m[i + 1] * h[i]
    e = y[i + 1] - y[i]
    r = u + v - 2 * e
    return float(y[i] + s * (u + s * (e - u - r + s * r)))


def rise(depth):
    """the meadow climbs gently to a flat crest"""
    k = np.clip((depth - 3) / (FAR - 3), 0, 1)
    return .5 * k * k * (3 - 2 * k)


def make_field():
    """12 floats per lily: x, z, height, scale | yaw, seed, opens at, closes at | ground, depth, fullness, 0"""
    g = np.random.default_rng(12)
    rows = [(0, 0, 1.12, SCALE, .30, .37, WAKE, SLEEP, 0, DIST, 1, 0)]
    for x, depth, size in meadow(g, LILIES):
        comes, leaves = sunlight(depth)
        rows.append((x, DIST - depth, g.uniform(.34, .64), SCALE * size, g.uniform(0, 6.28), g.random(),
                     comes + g.uniform(.0, .3), leaves + g.uniform(-.1, .25), rise(depth), depth, g.uniform(.80, 1.04), 0))
    return np.array(rows, "f4")


def make_grains(field):
    """8 floats per grain: lily, part of the flower (0-35 petals, 36-77 stamens), along, across | 4 random"""
    g, out = np.random.default_rng(3), []
    for i, f in enumerate(field):
        n = HERO_GRAINS if i == 0 else int(np.clip(3400 * (5 / f[9]) ** 1.5, 120, 3400))
        thread = g.random(n) < .22
        s = np.where(thread, g.uniform(.5, 1, n), g.beta(1.7, 1.2, n))
        part = np.where(thread, 36 + g.integers(0, 42, n), g.integers(0, 36, n))
        out.append(np.column_stack([np.full(n, i), part, s, g.uniform(-1, 1, n), g.random((n, 4))]))
    return np.concatenate(out).astype("f4")


def make_grass():
    """x, z, height, random | ground, lean x, lean z, depth"""
    g = np.random.default_rng(5)
    d = 1.5 * (FAR / 1.5) ** (g.random(GRASS) ** .8)
    x = g.uniform(-1, 1, GRASS) * (.23 * d + .15)
    clump = .62 + .38 * np.sin(x * 5.1 + 1.7 * np.sin(d * 3.1)) * np.sin(d * 4.3 + x * 2.)
    h = g.uniform(.09, .26, GRASS) * clump * (1 + d / 28)
    return np.column_stack([x, DIST - d, h, g.random(GRASS), rise(d), g.normal(0, .35, (GRASS, 2)), d]).astype("f4")


# --------------------------------------------------------------- shaders
QUAD = '''#version 430
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID&1, gl_VertexID>>1)*2.;
    gl_Position = vec4(uv*2.-1., 0, 1);
}
'''

# T seconds | EYE camera | FOC, ASP, SHY lens | LP, LI the light of the arc | S sun (x, height) and SI its strength
# SC its colour | D brightness of the day | HEART light inside the flowers | VEIN, VI light that runs along the veins
# DEW drops on the petals | LINE, SPREAD the golden line on the horizon and how far it has run
COMMON = '''#version 430
uniform float T, FOC, ASP, SHY, LI, SI, D, HEART, VEIN, VI, DEW, LINE, SPREAD;
uniform vec2 S;
uniform vec3 EYE, LP, SC;
const float PI = 3.14159265, LOOP = @LOOP@;
const vec3 GOLD = vec3(1., .62, .20), PALE = vec3(1., .80, .46);
struct Lily { vec4 a, b, c; };
layout(std430, binding = 0) buffer B0 { Lily F[]; };
layout(std430, binding = 1) buffer B1 { vec4 PATH[]; };

float h1(float x) { x = fract(x*.1031); x *= x+33.33; x *= x+x; return fract(x); }
float h2(vec2 p) {
    vec3 q = fract(vec3(p.xyx)*.1031);
    q += dot(q, q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float vn(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.-2.*f);
    return mix(mix(h2(i), h2(i+vec2(1, 0)), f.x), mix(h2(i+vec2(0, 1)), h2(i+vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { return vn(p)*.52+vn(p*2.03+7.1)*.27+vn(p*4.1+3.7)*.14+vn(p*8.3+1.9)*.07; }
vec4 lens(vec3 p) {
    vec3 q = p-EYE;
    float z = -q.z;
    return vec4(q.x*FOC/ASP, q.y*FOC+SHY*z, z*(60.05/59.95)-6./59.95, z);
}
vec2 pixel(vec3 p) { vec4 c = lens(p); return c.xy/c.w*vec2(540, 960); }
vec3 sundir() { return normalize(vec3(S.x, S.y+.02, -1.)); }
float hill(float depth) { return .5*smoothstep(3., 45., depth); }

// direct sunlight: the tall flower gets it first and loses it last, the meadow from the horizon towards us and back
float lit(vec3 p) {
    float depth = EYE.z-p.z, far = clamp(log(max(depth, 1.)/2.8)/log(45./2.8), 0., 1.);
    float tall = smoothstep(.55, 1.0, p.y-hill(depth));
    float a = mix(@B1@+1.5*(1.-far), .70, tall), b = mix(@DUSK@+1.0*far, 11.75, tall);
    return smoothstep(-.45, .65, T-a)*(1.-smoothstep(-.55, .55, T-b));
}
// wind: a quiet breeze, and one gust that crosses the meadow on the second beat
float gust(vec2 p, float t) {
    float q = t-@B2@+.05, c = q*3.7-1.5-.08*(2.8-p.y);
    return q<0. ? 0. : exp(-(p.x-c)*(p.x-c)*.9)*exp(-q*.55)*smoothstep(0., .45, q);
}
vec3 breeze(vec2 p, float t) {
    float w = 2.*PI*t/LOOP;
    vec3 b = vec3(sin(w*3.+p.x*1.3+p.y*.7)+.5*sin(w*7.+p.x*2.9), 0., .6*sin(w*4.+p.y*1.1+p.x))*.016;
    float q = t-@B2@-.3-p.x*.19;
    return b+vec3(gust(p, t)*.065-(q>0. ? .020*exp(-q*1.3)*sin(q*6.) : 0.), 0, 0);
}

// ---- the lily: everything about its shape at time t
float seedof(int l, int i) { return h1(F[l].b.y*913.7+float(i)*17.31); }
float awake(int l, float t) { return smoothstep(-.5, 1.5, t-F[l].b.z)*(1.-smoothstep(.2, 2.6, t-F[l].b.w)); }
float opening(int l, int f, float t, float late, float soft) {
    bool hero = l==0;
    float x = (t-F[l].b.z-(hero ? .22 : .07)*float(f)-late)/(hero ? 1.30 : 1.15);
    float y = x<=0. ? 0. : smoothstep(0., .36, x)*(1.-exp(-soft*x)*cos(5.*x));
    float z = clamp((t-F[l].b.w-(hero ? .13 : .06)*float(5-f)+late)/(hero ? 1.75 : 1.35), 0., 1.);
    return y*F[l].c.z*(1.-z*z*z*(z*(6.*z-15.)+10.));
}
vec3 stem(int l, float s, float t) {
    vec4 a = F[l].a;
    vec3 b = breeze(a.xy, t)*(.5+a.z);
    float r = h1(F[l].b.y*77.)-.5, nod = 1.-awake(l, t);
    b += vec3(r, 0, 0)*.10*a.z+vec3((r>0. ? 1. : -1.)*.045, -.030, .02)*nod*a.z;    // it hangs its head at night
    return vec3(a.x, F[l].c.x+a.z*s, a.y)+b*s*s;
}
struct Floret { vec3 o, a, t, v; float open, ped; };
Floret floret(int l, int f, float t, float late, float soft) {
    Floret r;
    r.open = opening(l, f, t, 0., 4.4);
    float k = clamp(r.open, 0., 1.08), phi = F[l].b.x+float(f)*PI/3.+(seedof(l, f)-.5)*.30;
    float el = mix(1.36, mix(-.02, .42, seedof(l, f+9)), smoothstep(0., 1., k*1.2));
    r.t = vec3(-sin(phi), 0, cos(phi));
    r.a = cos(el)*vec3(cos(phi), 0, sin(phi))+vec3(0, sin(el), 0);
    r.v = cross(r.a, r.t);
    r.ped = mix(.55, 1.75, k)*F[l].a.w;
    r.o = stem(l, 1., t)+r.a*r.ped;
    r.open = opening(l, f, t, late, soft);
    return r;
}
// two dry leaves that once wrapped the buds
vec3 bract(int l, int part, float s, float u, float t) {
    float sc = F[l].a.w, phi = F[l].b.x+.4+float(part-36)*2.6;
    vec3 r = vec3(cos(phi), 0, sin(phi)), b = vec3(-sin(phi), 0, cos(phi)), p = stem(l, 1., t)-vec3(0, .10*sc, 0);
    float len = mix(1.5, 2.1, seedof(l, part))*sc, ds = s/10.;
    for (int i = 0; i<10; i++) {
        float a = .75+2.0*pow((float(i)+.5)*ds, .8);
        p += (cos(a)*vec3(0, 1, 0)+sin(a)*r)*ds*len;
    }
    float w = .30*sc*pow(s+1e-5, .25)*pow(max(1.-s, 0.), .8)*1.3;
    return p+b*u*w+vec3(0, .5, 0)*u*u*w+r*w*.25*sin(s*17.+u*2.);
}
vec3 petal(int l, int part, float s, float u, float t) {
    if (part>=36) return bract(l, part, s, u, t);
    int f = part/6, k = part%6;
    float sc = F[l].a.w, r1 = seedof(l, part+30), r2 = seedof(l, part+70), r3 = seedof(l, part+110);
    Floret q = floret(l, f, t, 0., 4.4);
    float o = q.open, c = clamp(o, 0., 1.);
    float beta = float(k)*PI/3.+seedof(l, f+20)*6.28+(r1-.5)*.24;
    vec3 e = cos(beta)*q.t+sin(beta)*q.v, B = cross(q.a, e);
    float psi0 = mix(.34, .55, o), curl = mix(-.86, 2.75, o)*mix(.86, 1.12, r2);
    float len = mix(2.7, 4.6, c)*mix(.92, 1.08, r3)*sc;
    float wide = mix(.34, .37, c)*sc*pow(s+1e-5, .42)*pow(max(1.-s, 0.), .55)*1.93;
    vec3 p = q.o;
    float ds = s/14.;
    for (int i = 0; i<14; i++) {
        float a = psi0+curl*pow((float(i)+.5)*ds, 1.6);
        p += (cos(a)*q.a+sin(a)*e)*ds*len;
    }
    float a = psi0+curl*pow(s+1e-5, 1.6), tw = (r1-.5)*1.1*c*s;
    vec3 d = cos(a)*q.a+sin(a)*e, n = cross(d, B), B2 = cos(tw)*B+sin(tw)*n, n2 = cos(tw)*n-sin(tw)*B;
    float edge = pow(abs(u)+1e-5, 1.5)*smoothstep(0., .3, s)*mix(.01, .125, c)*sc;
    float ruffle = edge*sin(2.*PI*2.6*s+r2*6.28+1.6*u);
    if (l==0) ruffle += edge*.30*sin(2.*PI*7.3*s+r3*6.28+(u>0. ? 2. : 0.))*abs(u);
    return p+B2*wide*u+n2*(ruffle-.30*wide*u*u);
}
vec3 thread(int l, int part, float s, float t) {        // six stamens and one longer pistil in every floret
    int f = part/7, k = part%7;
    float r1 = seedof(l, part+150), r2 = seedof(l, part+190), sc = F[l].a.w;
    Floret q = floret(l, f, t, .12, 2.8);
    float o = q.open, c = clamp(o, 0., 1.), beta = (float(k)+.5)*PI/3.+seedof(l, f+20)*6.28+(r1-.5)*.3;
    vec3 e = cos(beta)*q.t+sin(beta)*q.v;
    if (k==6) e *= .2;
    vec3 a = normalize(cos(.30)*q.a+sin(.30)*e);
    vec3 b = normalize(vec3(0, .95, 0)+.62*q.a+mix(.35, .65, r2)*e);
    float len = mix(1.2, k==6 ? 7.0 : 6.6, smoothstep(0., 1., c))*mix(.88, 1.08, r1)*sc, ds = s/12.;
    vec3 p = q.o;
    for (int i = 0; i<12; i++)
        p += normalize(mix(a, b, clamp(pow((float(i)+.5)*ds, 1.2)*o, 0., 1.25)))*ds*len;
    return p;
}
// a hard edge between two flat tones, one pixel soft
float cut(float x, float a, float w) { return smoothstep(a-w, a+w, x); }
// the arc: a place on the path of its head
vec3 way(float x) {
    float i = clamp((x+5.)/6.4, 0., 1.)*1023.;
    int k = min(int(i), 1022);
    return mix(PATH[k].xyz, PATH[k+1].xyz, i-float(k));
}
'''

LIT = '''
// air between us and the meadow: it carries the colour of the sky and glows around the sun
vec3 mist(vec3 c, vec3 p) {
    float depth = EYE.z-p.z, high = p.y-hill(depth);
    vec2 q = (p.xy-EYE.xy)/max(depth, .1)-S;
    float near = exp(-length(q*vec2(.7, 1.))/.085);
    vec3 air = vec3(.0022, .0062, .019)+D*(vec3(.010, .060, .150)+SC*(.030+.42*near*SI));
    float k = 1.-exp(-max(depth-4.5, 0.)/mix(60., 46., D));
    k = max(k, .42*D*exp(-max(high, 0.)/.16)*smoothstep(5., 24., depth)*(.55+.9*vn(vec2(p.x*.5+T*.05, depth*.35))));
    return mix(c, air, clamp(k, 0., .9));
}
'''

# the shadow the main flower casts on itself, seen from the sun
SHADE = '''
uniform sampler2DShadow SHADOW;
vec3 fromsun(vec3 p) {
    vec3 l = sundir(), r = normalize(cross(vec3(0, 1, 0), l)), u = cross(l, r), q = p-vec3(0, 1.17, 0);
    return vec3(dot(q, r), dot(q, u), -dot(q, l))/vec3(.62, .62, 1.3);
}
float shadow(vec3 p) {
    vec3 q = fromsun(p)*.5+.5;
    float a = 0.;
    for (int i = 0; i<9; i++) a += texture(SHADOW, vec3(q.xy+(vec2(i%3, i/3)-1.)*.0011, q.z-.0045));
    return a/9.;
}
'''

PETAL_VS = '''
in vec2 st;
uniform int BASE;
out vec3 P, N, A;
out vec2 ab;
flat out ivec2 id;
out float back;
void main() {
    int l = BASE+gl_InstanceID/38, part = gl_InstanceID%38;
    float s = st.x, u = st.y;
    P = petal(l, part, s, u, T);
    vec3 E = petal(l, part, min(s+.02, 1.), u*.98, T)-petal(l, part, max(s-.02, .0), u*.98, T);
    float m = clamp(s, .03, .97);
    A = petal(l, part, m, min(u+.12, 1.), T)-petal(l, part, m, max(u-.12, -1.), T);
    N = normalize(cross(E, A)+1e-9);
    A = normalize(A+1e-9);
    vec3 c = stem(l, 1., T);
    back = dot(P-c, normalize(EYE-c))/F[l].a.w;
    ab = st;
    id = ivec2(l, part);
    gl_Position = lens(P);
}
'''
PETAL_SHADOW = '''
in vec2 st;
void main() { gl_Position = vec4(fromsun(petal(0, gl_InstanceID%38, st.x, st.y, T)), 1); }
'''
NOTHING = '''#version 430
void main() {}
'''

PETAL_FS = '''
in vec3 P, N, A;
in vec2 ab;
flat in ivec2 id;
in float back;
out vec4 o;
void main() {
    int l = id.x;
    bool leaf = id.y>=36, hero = l==0;
    float s = clamp(ab.x, 0., 1.), u = min(abs(ab.y), 1.), depth = EYE.z-P.z, seed = seedof(l, id.y+300);
    float px = fwidth(ab.y)+1e-4;
    vec3 v = normalize(EYE-P), n = normalize(N+1e-9), L = sundir();
    n *= dot(n, v)<0. ? -1. : 1.;
    float nv = clamp(dot(n, v), 0., 1.), open = clamp(opening(l, min(id.y, 35)/6, T, 0., 4.4), 0., 1.);
    float sun = lit(P)*SI, sh = hero ? shadow(P+n*.004) : mix(.25, 1., smoothstep(2.2, -1.5, back));
    float wob = (vn(vec2(s*6.+seed*40., ab.y*1.5))-.5)*.16;

    // three flat tones: shade, body, light
    float ao = smoothstep(-3.4, 2.0, back)*.6+.4*smoothstep(.02, .34, s);
    float key = (dot(n, normalize(vec3(-.55, .62, .60)))*.5+.5)*mix(.62, 1., ao)+wob;
    float w = fwidth(key)*.8+.006;
    vec3 shade = mix(vec3(.0006, .0060, .062), vec3(.0008, .0120, .165), D);
    vec3 body = mix(vec3(.0010, .0240, .235), vec3(.0010, .0480, .500), D);
    vec3 light = mix(vec3(.0040, .0850, .560), vec3(.0100, .1450, .880), D);
    if (seed>.6) body *= vec3(1., 1.18, 1.08);
    if (leaf) { shade = vec3(.012, .012, .010); body = vec3(.036, .030, .014); light = vec3(.110, .075, .026); }
    vec3 c = mix(shade, body, cut(key, .43, w));
    c = mix(c, light, cut(key, .80, w)*(1.-.55*D));
    float ray = sh*(.42+.75*abs(dot(n, L)))+wob*.7, rw = fwidth(ray)*.8+.01;
    c = mix(c, light, cut(ray, .62, rw)*min(sun*1.2, 1.));
    c = mix(c, mix(shade, body, .35), (1.-cut(ray, .34, rw))*min(sun, 1.)*.75);
    c *= mix(.80, 1.14, s);                                         // an airbrushed fade towards the throat
    if (!hero) c *= mix(.92, .74, smoothstep(6., 30., depth));

    // a brushed highlight on the shoulder of the petal
    float y = ab.y*(seed>.5 ? 1. : -1.), band = min(min(y-.22-.10*sin(s*9.+seed*20.), .62-y)*3., min(s-.34, .74-s)*5.);
    if (hero && !leaf) c = mix(c, mix(vec3(.030, .26, .95), vec3(.10, .42, 1.15), D), cut(band, .12, fwidth(band)+.01)*ao*(.45+.40*max(cut(key, .60, w), sun*sh)));

    // golden heart, in two steps
    float core = leaf ? 0. : (hero ? 1. : .55)*HEART*exp(-s*8.5)*(.15+.85*open)*(1.-.35*u*u), cw = fwidth(core)+.012;
    c = mix(c, vec3(.62, .30, .055), cut(core, .30, cw)*.85);
    c = mix(c, vec3(1.15, .78, .30), cut(core, .56, cw));
    vec3 q = LP-P;
    float lamp = LI/(1.+22.*dot(q, q));
    c *= 1.+1.8*lamp;

    // drawn veins: a midrib and two short strokes, thinner towards the tip; on the third beat gold runs through them
    float mid = 1.-smoothstep(.55, 1.55, u/px/mix(1.7, .7, s)), run = VI*exp(-(s-VEIN)*(s-VEIN)/.18*(s>VEIN ? 9. : 1.));
    mid *= smoothstep(.88, .74, s)*clamp(.10/px, 0., 1.);
    float two = (1.-smoothstep(.45, 1.4, abs(u-.46+.12*s)/px))*smoothstep(.12, .2, s)*smoothstep(.62, .48, s)*clamp(.05/px, 0., 1.);
    float vein = max(mid, two*.75);
    c = mix(c, shade*.8, vein*.75);
    c = mix(c, vec3(1.35, .85, .28), vein*min(run*1.2, 1.)*(hero ? 1. : .22));

    // dew: round drops with a dark foot and a white dot
    if (hero && !leaf && DEW>.01) {
        vec2 dc = vec2(s*17., ab.y*1.35+seed*9.), di = floor(dc), df = fract(dc)-.5;
        vec2 w2 = (df-(vec2(h2(di+3.), h2(di+9.))-.5)*.35)/((.14+.17*h2(di+seed*31.))*DEW+1e-4);
        float m = length(w2), keep = step(.66, h2(di*1.7+seed*53.))*smoothstep(.14, .25, s)*smoothstep(.94, .85, u);
        c = mix(c, shade, keep*(1.-smoothstep(.95, 1.15, m)));
        c = mix(c, mix(body, light, .8)+GOLD*lamp*.5, keep*(1.-smoothstep(.68, .88, m)));
        c = mix(c, vec3(.75, .95, 1.25)*(.5+.6*D), keep*(1.-smoothstep(.22, .36, length(w2-vec2(.28, -.25)))));
    }

    // ink: a line along the edge, heavier near the throat, and where the petal turns away
    float line = hero ? mix(3.1, 1.7, s)*(.85+.4*vn(vec2(s*5., seed*50.))) : mix(1.5, .75, smoothstep(5., 26., depth));
    float edge = (1.-u)/px, ink = 1.-smoothstep(line-.75, line+.55, edge);
    if (hero) ink = max(ink, (1.-smoothstep(.6, 1.7, nv/(fwidth(nv)+1e-4)))*smoothstep(.05, .12, s)*.9);
    if (!hero) ink *= mix(.85, .40, smoothstep(6., 30., depth));
    // the edge that looks at the sun burns gold just inside the line
    vec2 to = S-(P.xy-EYE.xy)/depth;
    float faces = dot(normalize((A*sign(ab.y)).xy+1e-5), normalize(to+1e-5));
    float gilt = (1.-smoothstep(line+1.6, line+2.9, edge))*smoothstep(-.05, .25, faces)*min(sun*1.15, 1.)*mix(.35, 1., sh)*smoothstep(.04, .16, s);
    if (!hero) gilt *= .30*smoothstep(22., 6., depth);
    c = mix(c, mix(SC, PALE, .35)*1.35, gilt);
    float glint = (1.-smoothstep(line+1., line+2.2, edge))*lamp;
    c += GOLD*glint*.55;
    c = mix(c, mix(vec3(.0006, .0026, .018), SC*.30, gilt*.55), ink);
    o = vec4(clamp(mist(c, P), 0., 3.), 0);
    if (any(isnan(o))) o = vec4(0);
}
'''

# stems, flower stalks, stamens, pistils and anthers: ribbons that face the camera, never thinner than 1.2 pixels
STRAND_VS = '''
in vec2 st;
uniform int BASE;
out vec3 P;
out vec4 q;
flat out ivec2 id;
flat out int kind;
out float thin, back;
vec3 at(int l, int i, float s) {
    if (i==0) return stem(l, s, T);
    if (i<7) { Floret f = floret(l, i-1, T, 0., 4.4); return mix(stem(l, 1., T), f.o+f.a*F[l].a.w*.10, s); }
    if (i<49) return thread(l, i-7, s, T);
    int j = i-49;
    vec3 tip = thread(l, j, 1., T), d = normalize(tip-thread(l, j, .93, T)+1e-6);
    if (j%7==6) return tip+d*(s-.3)*.16*F[l].a.w;
    // an anther is hinged at its middle and swings on the tip of the stamen
    float r = seedof(l, j+400)*6.28+.5*sin(2.*PI*T/LOOP*5.+float(j));
    vec3 a = normalize(cross(d, vec3(cos(r), .3, sin(r)))+d*.35), k = vec3(0, -1, 0);
    float x = s-.5;
    return tip+(a*x*.50+k*x*x*.36)*F[l].a.w;
}
void main() {
    int l = BASE+gl_InstanceID/91, i = gl_InstanceID%91;
    float s = st.x, sc = F[l].a.w;
    kind = i==0 ? 0 : i<7 ? 1 : i<49 ? 2 : 3;
    int j = i<49 ? i-7 : i-49;
    bool pistil = kind>=2 && j%7==6;
    float o = kind>=2 ? opening(l, j/7, T, .12, 2.8) : 1.;
    bool dead = kind>=2 && (l>0 && (j%2==1 || pistil) || o<=0.);
    P = at(l, i, s);
    vec2 a = pixel(at(l, i, max(s-.03, 0.))), b = pixel(at(l, i, min(s+.03, 1.))), d = b-a;
    d = length(d)>1e-4 ? normalize(d) : vec2(0, 1);
    float w = kind==0 ? mix(.17, .125, s)*(1.+.5*smoothstep(.985, 1., s))
        : kind==1 ? mix(.085, .115, s)+.075*exp(-(s-.86)*(s-.86)*70.)       // the ovary swells below the petals
        : kind==2 ? mix(.027, .015, s)
        : (pistil ? .040 : .068)*pow(max(4.*s*(1.-s), 0.)+1e-6, .38);
    if (kind>=2) w *= smoothstep(.0, .35, o);
    float depth = EYE.z-P.z, hw = w*sc*FOC*960./depth, use = max(hw, kind==3 ? hw : .62);
    thin = hw/max(use, 1e-4);
    vec4 c = lens(P);
    c.xy += vec2(-d.y, d.x)*st.y*use/vec2(540, 960)*c.w;
    q = vec4(s, st.y, -d.y, d.x);
    back = dot(P-stem(l, 1., T), normalize(EYE-P))/sc;
    id = ivec2(l, i);
    if (dead) c = vec4(2, 2, 2, 1);
    gl_Position = c;
}
'''

STRAND_FS = '''
in vec3 P;
in vec4 q;
flat in ivec2 id;
flat in int kind;
in float thin, back;
out vec4 o;
void main() {
    float s = q.x, depth = EYE.z-P.z, y = clamp(q.y, -1., 1.), py = fwidth(q.y)+1e-4, edge = (1.-abs(y))/py;
    bool hero = id.x==0;
    vec3 l = LP-P;
    float sun = lit(P)*SI*(hero ? mix(.4, 1., shadow(P)) : 1.), near = LI/(1.+22.*dot(l, l)), ao = smoothstep(-4., 3., back);
    vec2 toward = normalize(S-(P.xy-EYE.xy)/depth+1e-5);
    float side = dot(q.zw, toward)*y;                       // which half of the strand looks at the sun
    vec3 ink = vec3(.0008, .0034, .014), c;
    float line = hero ? 2.0 : 1.1, wide = clamp((1./py-line)/2., 0., 1.);
    if (kind<2) {
        vec3 shade = mix(vec3(.0020, .0085, .0100), vec3(.0030, .0190, .0150), D), body = mix(vec3(.0050, .0250, .0240), vec3(.0110, .0680, .0300), D);
        float half_ = cut(-q.z*y*.8+.10+.12*sin(s*23.)*float(kind==0), 0., py);
        c = mix(shade, body, half_);
        if (kind==1) c = mix(c, body*1.5, cut(exp(-(s-.86)*(s-.86)*70.), .5, .05)*half_);
        if (kind==0) c *= mix(.35, 1., smoothstep(.25, .9, s));
        c += GOLD*near*.10*half_;
        c = mix(c, mix(SC, PALE, .3)*1.25, cut(side, .52, py)*min(sun, 1.)*.95);
        c = mix(c, ink, (1.-smoothstep(line-.7, line+.6, edge))*wide*.9);
    } else if (kind==2) {
        c = mix(vec3(.0015, .020, .26), mix(vec3(.010, .100, .70), vec3(.004, .070, .62), D), cut(s, .22, .1))*mix(.45, 1., ao);
        c = mix(c, vec3(.03, .30, 1.1), .55*cut(s, .72, .04)*ao);
        c = mix(c, GOLD, clamp(HEART*exp(-s*11.)*.8, 0., 1.));
        c += GOLD*near*.10;
        c = mix(c, vec3(1.2, .8, .3), min(VI, 1.)*.8*exp(-(s-VEIN*1.2)*(s-VEIN*1.2)/.02));
    } else {
        vec3 body = vec3(.80, .40, .070)*mix(.42, 1., D*.7+.3*ao), shade = vec3(.30, .110, .022)*mix(.45, 1., D);
        c = mix(shade, body, cut(q.w*y*.6-q.z*y*.6+.18, 0., py));
        c = mix(c, vec3(1.3, .95, .42), cut(side, .30, py)*min(sun+VI*.6, 1.));
        c += GOLD*near*.25;
        if (!hero) c *= mix(1., .55, smoothstep(5., 12., depth));
        c = mix(c, vec3(.050, .020, .010), (1.-smoothstep(line-.8, line+.3, edge))*wide*(hero ? .95 : .3));
    }
    c *= thin;
    o = vec4(clamp(mist(c, P), 0., 3.), 0);
    if (any(isnan(o))) o = vec4(0);
}
'''

GRASS_VS = '''
in vec2 st;
in vec4 a, b;
out vec3 col;
void main() {
    float s = st.x, depth = b.w, w = 2.*PI*T/LOOP;
    bool ear = a.w>.982 && depth>3.4;                                   // some blades carry a seed head
    float wind = gust(a.xy, T), tall = a.z*(ear ? 1.55 : 1.);
    vec2 lean = b.yz*(ear ? .5 : 1.)+vec2(sin(w*3.+a.x*1.3+a.y*.7)+.5*sin(w*8.+a.x*3.1+a.w*6.), .5*sin(w*4.+a.y))*.13;
    lean += vec2(.66, .10)*wind*(.6+.6*a.w);
    vec3 p = vec3(a.x, b.x, a.y)+vec3(lean.x*s*s, s*(1.-.16*dot(lean, lean)), lean.y*s*s)*tall;
    float shape = ear ? mix(.45, 1.5*pow(max(sin(PI*clamp((s-.60)/.40, 0., 1.)), 0.)+1e-5, .7), step(.63, s))+.12 : (1.-s*.92)*(.7+.6*h1(a.w*731.));
    float hw = .0052*shape*FOC*960./depth, use = max(hw, .62);
    vec4 c = lens(p);
    c.x += st.y*use/540.*c.w;
    vec3 l = LP-p;
    float sun = lit(p+vec3(0, .1, 0))*SI, tone = h1(a.w*377.+3.);
    float patch_ = vn(a.xy*vec2(1.1, .55)+3.)*.65+tone*.45, t1 = smoothstep(.50, .54, patch_), t2 = smoothstep(.74, .78, patch_);
    vec3 dark = mix(vec3(.0005, .0016, .0036), mix(vec3(.0012, .0044, .0080), vec3(.0024, .0085, .0125), t1), smoothstep(.1, .5, s));
    vec3 day = mix(vec3(.0010, .0070, .0085), mix(vec3(.0030, .0210, .0170), vec3(.0095, .0420, .0170), t1), smoothstep(.1, .5, s));
    vec3 k = mix(dark, day, D);
    vec2 to = (p.xy-EYE.xy)/depth-S;
    float ahead = exp(-abs(to.x)/.10), tip = smoothstep(.40, .62, s);
    k = mix(k, SC*mix(.13, .62, ahead)*(ear ? 1.3 : 1.), min(sun, 1.)*tip*t2*mix(.3, 1., smoothstep(1.8, 7., depth))*(.35+.65*ahead));
    k = mix(k, SC*.34, smoothstep(.62, .98, wind)*tip*(.15+.85*t1)*(.25+.75*min(sun, 1.))*.75);
    k += GOLD*tip*(LI*.13/(1.+7.*dot(l, l))*(.2+.8*t2)+LINE*.030*smoothstep(9., 42., depth)*exp(-abs(to.x)/(.02+SPREAD*.5))*t1);
    // a drop on the tip here and there
    float drop = step(.965, h1(a.w*911.))*smoothstep(.90, 1., s)*DEW*step(depth, 9.)*smoothstep(1.8, 3.5, depth);
    k += (vec3(.10, .16, .30)+SC*lit(p)*2.)*drop*(.6+.4*sin(w*8.+a.w*90.));
    col = mist(k*mix(.5, 1., hw/use), p);
    gl_Position = c;
}
'''
GRASS_FS = '''#version 430
in vec3 col;
out vec4 o;
void main() { o = vec4(clamp(col, 0., 3.), 0); }
'''

SKY_FS = '''
in vec2 uv;
uniform float GLOW;
out vec4 o;
float lumps(vec2 p) {                                      // round billows that melt into each other
    float a = 0.;
    vec2 i = floor(p), f = fract(p);
    for (int y = -1; y<2; y++) for (int x = -1; x<2; x++) {
        vec2 g = vec2(x, y), h = vec2(h2(i+g+11.), h2(i+g+47.)), q = g+.12+.76*h-f;
        a += exp(-dot(q, q)*7.5);
    }
    return clamp(1.+log(a+1e-5)/7.5*1.5, 0., 1.2);
}
// how deep inside a cumulus bank a point is; the banks grow with the day and leave the middle low
float tower(vec2 p, float lay, float fine) {
    vec2 q = vec2(p.x+lay*.37+T*(.0011+.0008*lay), p.y);
    float open = smoothstep(.02, .19, abs(p.x-.012)), hump = vn(vec2(q.x*15.+lay*9.+4., 2.));
    float top = .010+.016*lay+(.030+.105*open*(1.-.30*lay))*(.25+1.05*hump)*smoothstep(.05, .85, D);
    float b = lumps(q*vec2(26., 30.)+lay*5.)*.62+lumps(q*vec2(58., 66.)+3.)*(.10+.17*fine)+fine*lumps(q*vec2(130., 150.)+8.)*.11;
    return (top-p.y)*17.+(b-.70)*1.55;
}
void main() {
    vec2 s = uv*2.-1.;
    vec2 p = vec2(s.x*ASP/FOC, (s.y-SHY)/FOC-.0035);
    if (p.y<-.03) { o = vec4(mix(vec3(.0006, .0015, .0035), vec3(.002, .012, .012), D), 0); return; }
    float e = max(p.y, 0.), d = length(p-S), dx = p.x-S.x, unit = fwidth(p.x)+1e-5;
    // night, with stars that sparkle in four points
    vec3 c = mix(vec3(.0014, .0070, .0260), vec3(.0004, .0016, .0090), smoothstep(0., .26, e));
    c *= 1.-.6*exp(-e/.045)*min(LINE, 1.);
    float drift = T<8. ? T : T-LOOP, dark = 1.-smoothstep(.05, .45, D);
    if (dark>0.) {
        vec2 w = p+vec2(drift*.0011, -drift*.0004);
        float milky = exp(-pow(abs(w.x*.80+w.y*.6-.13)/.065, 2.))*fbm(w*16.);
        c += vec3(.0030, .0095, .0230)*(smoothstep(.30, .36, milky)*.5+smoothstep(.46, .52, milky)*.5)*dark;
        for (int i = 0; i<3; i++) {
            float n = i==0 ? 24. : i==1 ? 80. : 210.;
            vec2 g = w*n+float(i)*17., j = floor(g), f = fract(g)-.5;
            float h = h2(j+7.), lim = i==0 ? .86 : i==1 ? .93 : .91-.10*milky;
            if (h<lim) continue;
            f -= (vec2(h2(j+31.), h2(j+57.))-.5)*.5;
            float blink = .60+.40*sin(drift*(1.5+2.5*h2(j+5.))+h*90.);
            float star = i==0 ? (exp(-abs(f.x)*85.-abs(f.y)*12.)+exp(-abs(f.y)*85.-abs(f.x)*12.))*blink*1.1+exp(-dot(f, f)*900.)*1.3
                : exp(-dot(f, f)*(i==1 ? 150. : 26.))*h2(j+91.)*(i==1 ? .8 : .10);
            c += mix(vec3(.50, .72, 1.), vec3(1., .82, .55), step(.75, h2(j+77.)))*star*smoothstep(.015, .10, e)*dark;
        }
    }
    // day: clear painted blue that melts into gold
    vec3 day = mix(vec3(.022, .200, .430), vec3(.0015, .044, .180), smoothstep(.03, .29, e));
    day = mix(day, vec3(.34, .36, .30), exp(-e*e/.0042)*.75);
    day = mix(day, vec3(.86, .46, .115), exp(-e/.026)*.90);
    day = mix(day, mix(SC*vec3(1., 1.16, 1.30)*.95, vec3(.52, .80, .66), smoothstep(.05, .17, d)), clamp((exp(-d/.046)*1.0+exp(-d/.10)*.26)*SI, 0., .95));
    c = mix(c, day, D);
    c += GOLD*LINE*exp(-e/.0032)*exp(-abs(dx)/(.004+SPREAD));
    c += vec3(1., .52, .11)*GLOW*exp(-e/(.014+.012*exp(-dx*dx/.01)))*exp(-abs(dx)/(.03+SPREAD*.7))*.55;
    // the disc: white, with one clean ring of light
    float disc = 1.-smoothstep(@DISC@-unit, @DISC@+unit, d), ring = 1.-smoothstep(@DISC@*1.36-unit*2., @DISC@*1.36+unit*2., d);
    c = mix(c, mix(c, SC*1.5, .42), ring*smoothstep(0., .4, SI));
    c = mix(c, mix(vec3(1.7, 1.02, .36), vec3(2.1, 1.75, 1.05), smoothstep(-.02, .08, S.y)), disc*smoothstep(0., .12, SI));
    // cumulus in three flat tones, far layer first; lit on the side of the sun
    float cover = 0., grow = smoothstep(.06, .32, D);
    if (grow>0. && e<.33) for (int k = 1; k>=0; k--) {
        float lay = float(k), a = tower(p, lay, 1.), w = fwidth(a)*.8+.01, in_ = cut(a, 0., w)*grow;
        if (in_<=0.) continue;
        vec2 to = normalize(S-p+1e-5);
        vec2 up = normalize(to+vec2(0., .55));
        float a0 = tower(p, lay, .0), da = a0-tower(p+up*.0125, lay, .0), db = a0-tower(p+to*.0040, lay, .0), glow = exp(-d/.15), thinness = exp(-max(a, 0.)*1.1);
        vec3 shade = mix(vec3(.062, .160, .350), vec3(.100, .215, .400), lay), body = mix(vec3(.115, .235, .430), vec3(.190, .290, .430), lay);
        body = mix(body, vec3(.66, .43, .20), .75*glow+.35*exp(-e/.05));
        shade = mix(shade, vec3(.36, .25, .17), .55*exp(-e/.035)+.30*glow);
        vec3 light = mix(vec3(1.05, .74, .38), vec3(1.45, 1.10, .62), glow);
        vec3 m = mix(shade, body, cut(da*.45+thinness*.42, -.10, .05));
        m = mix(m, light, cut(da*.50+thinness*.52, .40, .035)*(.35+.65*SI));
        m = mix(m, light*1.25, cut(db+thinness*.30, .36, .02)*SI*(.4+.6*glow));
        m = mix(m, day, mix(.10, .42, lay)+.35*exp(-e/.012));
        c = mix(c, mix(c, m, smoothstep(.05, .5, D)), in_);
        cover = max(cover, in_);
    }
    // a few high brush strokes
    float st = fbm(vec2(p.x*7.+p.y*9.+T*.02, p.y*95.-p.x*22.)), zone = smoothstep(.12, .17, e)*smoothstep(.33, .24, e);
    c = mix(c, mix(vec3(.10, .26, .50), SC*vec3(1., 1.15, 1.5), exp(-d/.16)), smoothstep(.60, .66, st)*zone*.42*D*(1.-cover)*sin(PI*T/LOOP));
    o = vec4(c, ((disc*1.0+.38*exp(-d/.030))*SI*(1.-.45*cover))+.004*(1.-.5*cover));  // alpha feeds the light shafts and tells sky from cloud
}
'''

GRAIN_VS = '''
in vec4 a, b;
out vec3 col;
flat out int star;
vec3 trail(float x, float q, vec3 r, float stop, out float loose) {     // x: seconds from the start of the loop
    float lag = mix(.92, .60, smoothstep(-.6, 0., x)), y = x-q*lag, d = .08;
    float z = y<stop-d ? y : stop-d*exp(-(y-stop+d)/d);
    loose = max(y-stop, 0.);
    float f = r.y*6.2832, w = sqrt(-2.*log(max(r.z, 1e-3)));
    float wide = .0012+.014*q*q+.040*pow(q, 6.)+.013*(1.-exp(-loose*2.2));
    return way(z)+vec3(cos(f), sin(f), sin(f*3.+1.))*w*wide;
}
float smoother(float x) { x = clamp(x, 0., 1.); return x*x*x*(x*(6.*x-15.)+10.); }
void main() {
    int l = int(a.x+.5), part = int(a.y+.5);
    float s = a.z, u = a.w, q = pow(b.x, 1.9), size = 1., light = 0., loose, free = 1., big = 1.;
    bool petals = part<36;
    vec3 p = vec3(0), r = b.yzw, tone = GOLD;
    float born = F[l].b.z, shut = F[l].b.w, k = h1(b.y*931.+b.z*77.);
    float stop = l==0 ? -.30+.66*b.y : min(-.20+1.6*b.y, .36);
    float tb = shut+(petals ? .15+.95*(1.-s) : .0+.35*b.y)+.55*b.w;          // the closing flower lets it go
    if (T<6.6 && T<born+(l==0 ? 2.6 : .5)) {
        p = trail(T, q, r, stop, loose);
        float e;
        if (l==0) {
            // what hangs in the air sinks into the opening flower
            float t1 = .75+1.3*k, x = clamp((T-t1)/(.9+.3*b.w), 0., 1.);
            e = x*x*(1.35-.35*x);
            Floret h = floret(0, (part%36)/6, T, 0., 4.4);
            p += vec3(.05*sin(b.y*50.+T), -.045, .03)*loose*loose*.35*(1.-e);
            p = mix(p, h.o+h.a*F[0].a.w*b.z*.8, e);
            p += vec3(cos(b.z*6.28+e*7.), .6*sin(b.z*6.28+e*7.)+.5, sin(b.y*6.28+e*7.))*sin(PI*e)*(.02+.16*b.w*h1(b.x*517.));
            light = (1.-smoothstep(.80, 1., x))*mix(1., .16, sqrt(e));
        } else {
            // the rest runs along the horizon and comes over the meadow with the light
            vec3 far = vec3((b.z*2.-1.)*9.2, .50+.22+.55*b.w*b.w*b.w, -41.);
            float t1 = .42+.35*k, e1 = smoother((T-t1)/(.75+.10*abs(far.x+4.4)+.4*b.w));
            float t2 = born+.12+.3*b.w, t0 = min(t2-1.0, 3.3+.6*k), x = clamp((T-t0)/(t2-t0), 0., 1.);
            e = x*x*(1.35-.35*x);
            p = mix(p, far, e1);
            vec3 goal = stem(l, 1., T)+vec3(cos(b.y*40.), 1.2+2.*b.z, sin(b.y*40.))*F[l].a.w*.5;
            p = mix(p, goal, e)+vec3(.5*sin(b.w*40.+e*5.), .16+.25*b.x, 0.)*sin(PI*e)*(.4+.5*b.z);
            light = (1.-smoothstep(.85, 1., x))*mix(mix(1., .55, e1), 1., e);
            light *= mix(1., .9+1.6*sin(b.x*60.+T*4.)*sin(b.x*60.+T*4.), e1);
            e = max(e1*.8, e);
        }
        light *= mix(1.25, 1.9, smoothstep(0., .5, loose))*(1.+1.6*exp(-q*14.)*(1.-smoothstep(0., .3, loose)));
        tone = mix(PALE, GOLD, smoothstep(0., .25, q+loose));
        free = e;
    } else if (T<tb) {
        // by day a little pollen floats around the flowers and shows where the sun is behind it
        float i = fract(b.x*13.+T*(.05+.05*b.w)), on = smoothstep(born+.9, born+2.2, T)*(1.-smoothstep(tb-.7, tb-.1, T));
        if (b.y>(l==0 ? .030 : .10) || on<=0.) light = 0.;
        else {
            float w = 2.*PI*T/LOOP;
            p = stem(l, 1., T)+vec3((b.z-.5)*(l==0 ? 1.1 : .9)+.05*sin(w*5.+b.w*40.), -.22+.75*i, (b.w-.5)*.9);
            p.x += gust(p.xz, T)*.30;
            vec2 to = (p.xy-EYE.xy)/(EYE.z-p.z)-S;
            light = on*sin(PI*i)*lit(p)*(.05+1.9*exp(-length(to)/.06))*(.6+.4*sin(T*5.+b.z*60.));
            tone = SC; big = .55;
        }
    } else {
        float age = T-tb;
        p = petals ? petal(l, part, s, u, tb) : thread(l, part-36, s, tb);
        float grow = F[l].a.w/.068, up = .09*age+.070*age*age, w = 1.1*age+b.y*1.3;
        p += vec3(.050*sin(p.y*7.+w*1.7+p.x*2.)+.07*age*(b.y-.45), up*(.55+.9*b.z), .06*sin(p.x*6.+w*1.3))
            *min(age*1.4, 1.)*mix(.7, 1., grow);
        float t1 = max(12.05+.9*b.w+.35*b.z, tb+.35), t2 = 14.05+1.3*b.y;
        float e = smoother((T-t1)/(t2-t1)), turn = e*8.+float(l)*.7+b.z*.9;
        vec3 goal = trail(T-LOOP, q, r, stop, loose);
        p = mix(p, goal, e)+vec3(cos(turn), .7*sin(turn), sin(turn))*sin(PI*e)*(.07+.12*b.x);
        float ember = (.9*exp(-age/.35)+.40)*(.72+.28*sin(b.y*40.+T*(3.+4.*b.z)));
        float whole = mix(1.25, 1.9, smoothstep(0., .5, loose))*(1.+1.6*exp(-q*14.)*(1.-smoothstep(0., .3, loose)));
        light = mix(ember, whole, smoothstep(.5, 1., e))*min(1., age*6.);
        tone = mix(mix(GOLD, vec3(1., .50, .12), b.y*.6), mix(PALE, GOLD, smoothstep(0., .25, q+loose)), e);
        free = 1.-e;
    }
    if (fract(b.z*19.+b.w*7.)>.66) light = 0.;             // fewer, clearer points
    if (light<=0.) { star = 0; gl_Position = vec4(2, 2, 2, 1); gl_PointSize = 1.; col = vec3(0); return; }
    vec4 c = lens(p);
    float depth = max(c.w, .3);
    size = mix(.0010, .0021*(.6+1.6*pow(b.z, 5.)), free)*big*FOC*960./depth;
    star = fract(b.w*37.+b.x*11.)>.965 && light>.02 ? 1 : 0;
    size *= 1.25;
    float px = max(size, 1.15);
    light *= min(size/px, 1.)*min(size/px, 1.)*mix(.044, .62, free);
    if (l>0) light *= mix(1., 1.9, free);
    col = tone*light*smoothstep(.35, .9, c.w);
    gl_Position = c;
    if (star==1) { px = max(px, 2.2)*3.6*(.55+.45*sin(T*2.*PI*18./LOOP+b.z*50.)); col = tone*(.20+.75*free)*min(light*30., 1.)*smoothstep(.35, .9, c.w); }
    gl_PointSize = px*2.6;
}
'''
RIBBON_VS = '''
in vec2 st;
uniform int MODE;
out vec2 q;
flat out float power;
vec3 at(float s, int i) {
    if (MODE==0) {
        float x = T<8. ? T : T-LOOP, lag = mix(.92, .60, smoothstep(-.6, 0., x));
        return way(min(x-s*.72*lag, .36));
    }
    float f = float(i), head = (T-@B2@+.15-.16*f)*2.3-1.25-.10*f, x = head-s*(.75+.25*h1(f+3.)), z = -.25-.55*f;
    float turn = 2.*PI*smoothstep(-.26, .26, x-(h1(f+8.)-.5)*.9), r = i%2==0 ? .070+.012*f : 0.;
    return vec3(x-r*sin(turn), .98+.15*f*(i%2==0 ? 1. : -.30)+.035*sin(x*2.6+f*2.)+r*(1.-cos(turn)), z);
}
void main() {
    float s = st.x;
    int i = gl_InstanceID;
    vec3 p = at(s, i);
    vec2 a = pixel(at(max(s-.012, 0.), i)), b = pixel(at(min(s+.012, 1.), i)), d = b-a;
    d = length(d)>.02 ? normalize(d) : vec2(1, 0);
    float x = T<8. ? T : T-LOOP, wide;
    if (MODE==0) {
        wide = 8.5*pow(s+1e-5, .45)*pow(max(1.-s, 0.), .9)*1.5;
        power = smoothstep(-2.3, -1.1, x)*(1.-smoothstep(.42, .80, x));
    } else {
        float t = T-@B2@+.15-.16*float(i);
        wide = 1.5*pow(max(4.*s*(1.-s), 0.)+1e-6, .7);
        power = smoothstep(0., .25, t)*(1.-smoothstep(.75, 1.35, t))*.42;
    }
    vec4 c = lens(p);
    c.xy += vec2(-d.y, d.x)*st.y*wide/vec2(540, 960)*c.w;
    q = st;
    if (power<=0.) c = vec4(2, 2, 2, 1);
    gl_Position = c;
}
'''
RIBBON_FS = '''
in vec2 q;
flat in float power;
uniform int MODE;
out vec4 o;
void main() {
    float y = abs(q.y), s = q.x;
    if (MODE==1) { o = vec4(vec3(.62, .78, .92)*power, 0); return; }
    vec3 c = mix(vec3(1., .52, .10)*.55, vec3(1.5, 1.15, .55), 1.-smoothstep(.40, .55, y+s*.45));
    o = vec4(c*power*(1.-smoothstep(.55, 1., s)), 0);
}
'''
GRAIN_FS = '''#version 430
in vec3 col;
flat in int star;
out vec4 o;
void main() {
    vec2 q = gl_PointCoord*2.-1.;
    float d = dot(q, q);
    if (d>1.) discard;
    float a = star==1 ? (exp(-abs(q.x)*22.-abs(q.y)*3.6)+exp(-abs(q.y)*22.-abs(q.x)*3.6)+exp(-d*60.))*(1.-d)*1.2 : smoothstep(.62, .22, d)*1.05;
    o = vec4(col*a, 0);
}
'''

DOWN = '''#version 430
in vec2 uv;
uniform sampler2D S;
out vec4 o;
void main() {
    vec2 t = 1./vec2(textureSize(S, 0));
    vec4 c = texture(S, uv)*4.;
    for (int i = 0; i<4; i++) c += texture(S, uv+t*vec2(i&1, i>>1)*2.-t);
    for (int i = 0; i<4; i++) c += texture(S, uv+t*(vec2(i&1, i>>1)*4.-2.))*.5;
    o = c/10.;
}
'''

UP = '''#version 430
in vec2 uv;
uniform sampler2D S, B;
uniform float K;
out vec4 o;
void main() {
    vec2 t = 1./vec2(textureSize(S, 0));
    vec4 c = vec4(0);
    for (int y = -1; y<2; y++) for (int x = -1;x<2;x++) c += texture(S, uv+t*vec2(x, y))
        *float((2-abs(x))*(2-abs(y)));
    o = texture(B, uv)+c/16.*K;
}
'''

# light shafts: every pixel looks towards the sun and counts how much of it is not covered
RAYS = '''#version 430
in vec2 uv;
uniform sampler2D S;
uniform vec2 AT;
out vec4 o;
void main() {
    float a = 0., w = 1., all = 0., j = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)))*43758.5453);
    vec2 d = (AT-uv)/96.;
    for (int i = 0; i<96; i++) {
        a += textureLod(S, uv+d*(float(i)+j), 0.).a*w;
        all += w;
        w *= .9887;
    }
    o = vec4(a/all);
}
'''

FINAL = '''#version 430
in vec2 uv;
uniform sampler2D S, B, R;
uniform vec3 FLASH, SC;
uniform float RAY, D, HIT, DRIFT;
uniform vec2 AT;
out vec4 o;
float h1(float n) { return fract(sin(n*78.233)*43758.5453); }
// one ring of shafts around the sun, each with its own place, width, reach and breath: (soft body, crisp core)
vec2 shafts(float turn, float n, float move, float len, float seed) {
    float x = turn*n+move, i = floor(x), k = mod(i, n)+seed;
    float a = h1(k+1.), b = h1(k+n+7.), d = h1(k+2.*n+13.), wide = mix(.16, .40, b);
    float y = (x-i-.5-(a-.5)*.20)/wide, lit = smoothstep(.22, .55, d)*(.72+.28*sin(DRIFT*(5.+6.*a)+b*40.));
    float reach = mix(.60, 1.70, h1(k+3.*n+19.)), fade = smoothstep(reach, reach*.18, len);
    float body = smoothstep(-1., -.55, y)*smoothstep(1., .10, y), core = smoothstep(-.62, -.50, y)*smoothstep(.12, -.10, y);
    return vec2(body, core*smoothstep(reach*.75, reach*.10, len))*lit*fade;
}
void main() {
    vec3 c = texture(S, uv).rgb*1.30+texture(B, uv).rgb*vec3(1.05, .96, .92)*mix(.12, .095, D);
    vec2 t = 1.5/vec2(textureSize(R, 0));
    float ray = 0.;
    for (int i = 0; i<9; i++) ray += texture(R, uv+(vec2(i%3, i/3)-1.)*t).r/9.;
    ray = pow(ray, 1.5);
    vec2 a = (uv-AT)*vec2(1., 1.7778);
    float len = length(a), turn = atan(a.y, a.x)/6.2831853+.5, mark = texture(S, uv).a/.004;
    c += vec3(1., .56, .14)*ray*RAY*exp(-len*3.2);
    vec2 fan = shafts(turn, 17., DRIFT*.5, len*.8, 3.)*vec2(.62, .30)+shafts(turn, 31., -DRIFT, len, 11.)*vec2(.66, .55)
             + shafts(turn, 83., DRIFT*1.9, len*1.3, 29.)*vec2(.16, .30);
    fan = min(fan, vec2(1.));
    float open = mix(.62, 1., clamp(pow(max(ray, 0.), .6667)*len/.075, 0., 1.))*min(RAY*1.35, 1.25)*smoothstep(.11, .22, len);
    float air = smoothstep(.75, 1., mark), cloud = smoothstep(.2, .5, mark)*(1.-air), solid = 1.-smoothstep(0., .4, mark);
    float land = smoothstep(.03, -.06, a.y+max(AT.y-.525, 0.)*1.7778), power = open*(fan.x*.66+fan.y*.46);
    // in the air: gold by the sun, lemon further out, and at last only a lighter blue - never grey
    float warm = exp(-len*len/mix(.085, .150, D));
    vec3 far_ = c*2.1+mix(vec3(.010, .034, .058), vec3(.055, .135, .165), D), near_ = mix(vec3(1.02, .98, .46), vec3(1.65, 1.10, .42), warm);
    vec3 glow = mix(far_, max(c, near_), smoothstep(.0, .75, warm));
    c = mix(c, glow, clamp(power, 0., .86)*(air+.30*cloud));
    c *= 1.-.10*air*open*(1.-fan.x)*exp(-len*2.2);
    c *= 1.+cloud*power*.22*vec3(1., .9, .6);
    // on grass and petals the light does not hang, it lands: what is bright there gets brighter
    c *= 1.+solid*power*mix(vec3(.20, .22, .16), vec3(2.3, 1.65, .55)*exp(-len*.9), land);
    // dust that shows only while it crosses a shaft
    for (int i = 0; i<2; i++) {
        float n = i==0 ? 30. : 52.;
        vec2 g = uv*vec2(1., 1.7778)*n+vec2(DRIFT*(1.1-.5*float(i)), -DRIFT*1.4)*(1.+float(i)*.6)+float(i)*31., q = floor(g);
        float k = h1(q.x*1.37+q.y*57.31+float(i)*9.), m = h1(k*91.+3.), z = h1(k*37.+5.);
        vec2 w = (fract(g)-.5-(vec2(m, z)-.5)*.6)*1080./n;
        float dot_ = exp(-dot(w, w)/mix(1.6, 5.5, m*m))*step(.62, k)*(.55+.45*sin(DRIFT*22.*(.5+m)+z*40.));
        c += vec3(1.35, .86, .26)*dot_*min(power*1.8, 1.)*mix(smoothstep(.62, .22, len), exp(-len*1.1), land)*(1.-.75*cloud)*mix(1., .5, solid);
    }
    vec2 f = (uv-FLASH.xy)*vec2(1., 1.7778);
    float r2 = dot(f, f);
    c += (vec3(1., .82, .50)*exp(-r2/.0012)*1.6+vec3(1., .62, .22)*(exp(-sqrt(r2)/.085)*.42+exp(-abs(f.y)/.006-abs(f.x)/.22)*.55))*FLASH.z;
    if (HIT>0. && HIT<1.) {                                 // speed lines that shoot out of the strike
        float an = atan(f.y, f.x)*19., k = floor(an), rd = sqrt(r2), rnd = fract(sin(k*78.233)*43758.5453), far = .10+.55*HIT+.30*rnd;
        float needle = smoothstep(far, far+.45, rd)*(.05+.13*rnd), side = abs(fract(an)-.5-.22*(rnd-.5));
        c += vec3(1., .74, .36)*smoothstep(needle, needle*.55, side)*step(.46, rnd)*step(far, rd)*(1.-HIT)*(1.-HIT)*.34;
    }
    float m = max(c.r, max(c.g, c.b));
    vec2 v = uv-.5;
    vec3 x = 1.-exp(-1.45*c);
    vec3 h = c/max(m, 1e-4)*(1.-exp(-1.45*m));
    c = mix(x, h, .55);
    c += vec3(.0004, .0011, .0036)*(1.-.8*dot(v, v));
    c *= 1.-.32*dot(v, v);
    c = pow(clamp(c, 0., 1.), vec3(1./2.2));
    c = mix(c, c*c*(3.-2.*c), .14+.20*D);                  // more contrast by day
    c.g = mix(c.g, max(c.g, min(c.r, c.b)), .85);              // blue and gold meet without turning purple
    c = max(mix(vec3(dot(c, vec3(.30, .59, .11))), c, 1.10+.14*D), 0.);
    o = vec4(c+(fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233)))*43758.5453)-.5)*1.6/255., 1);
}
'''


# --------------------------------------------------------------- scene
def grid(rows, cols):
    """(along, across) points of a strip and its triangles"""
    s, u = np.meshgrid(np.linspace(0, 1, rows + 1), np.linspace(-1, 1, cols + 1), indexing="ij")
    k = np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)
    tri = np.stack([k, k + 1, k + cols + 1, k + 1, k + cols + 2, k + cols + 1], -1)
    return np.stack([s, u], -1).reshape(-1, 2).astype("f4"), tri.reshape(-1).astype("i4")


class Scene:
    def __init__(self):
        c = self.ctx = moderngl.create_standalone_context(require=430)
        self.gpu = c.info["GL_RENDERER"]
        fill = {"@LOOP@": f"{T_END:.7f}", "@B1@": f"{BEATS[0]:.5f}", "@B2@": f"{BEATS[1]:.5f}", "@DUSK@": str(DUSK), "@DISC@": str(DISC)}

        def program(vs, fs, vs_extra="", fs_extra=""):
            both = []
            for s, extra in ((vs, vs_extra), (fs, fs_extra)):
                s = s if s.startswith("#version") else COMMON + LIT + extra + s
                for k, v in fill.items():
                    s = s.replace(k, v)
                both.append(s)
            return c.program(vertex_shader=both[0], fragment_shader=both[1])

        self.p_petal = program(PETAL_VS, PETAL_FS, "", SHADE)
        self.p_strand = program(STRAND_VS, STRAND_FS, "", SHADE)
        self.p_shadow = program(PETAL_SHADOW, NOTHING, SHADE)
        self.p_ribbon = program(RIBBON_VS, RIBBON_FS)
        self.p_grass, self.p_grain = program(GRASS_VS, GRASS_FS), program(GRAIN_VS, GRAIN_FS)
        self.p_sky, self.p_down, self.p_rays = program(QUAD, SKY_FS), program(QUAD, DOWN), program(QUAD, RAYS)
        self.p_up, self.p_final = program(QUAD, UP), program(QUAD, FINAL)
        self.full = {p: c.vertex_array(p, []) for p in (self.p_sky, self.p_down, self.p_up, self.p_rays, self.p_final)}
        self.scene_programs = self.p_petal, self.p_strand, self.p_shadow, self.p_grass, self.p_grain, self.p_ribbon, self.p_sky

        field = make_field()
        table, x, wide = np.zeros((1024, 4), "f4"), np.linspace(-5, 1.4, 1024), np.linspace(-5.4, 1.8, 1152)
        bell = np.exp(-.5 * (np.arange(-40, 41) / 13) ** 2)      # soft corners
        for k, v in enumerate(arc(wide).T):
            table[:, k] = np.interp(x, wide, np.convolve(v, bell / bell.sum(), "same"))
        self.table = table
        self.ssbo = c.buffer(field.tobytes()), c.buffer(table.tobytes())
        for i, b in enumerate(self.ssbo):
            b.bind_to_storage_buffer(i)

        def strips(prog, rows, cols, extra=()):
            v, k = grid(rows, cols)
            return c.vertex_array(prog, [(c.buffer(v.tobytes()), "2f", "st"), *extra], c.buffer(k.tobytes()))
        near = int((field[:, 9] < 12).sum())
        self.groups = ((0, 1, strips(self.p_petal, 60, 14), strips(self.p_strand, 44, 2)),
                       (1, near - 1, strips(self.p_petal, 20, 4), strips(self.p_strand, 18, 2)),
                       (near, len(field) - near, strips(self.p_petal, 10, 2), strips(self.p_strand, 9, 1)))
        self.v_shadow = strips(self.p_shadow, 40, 8)
        self.v_grass = strips(self.p_grass, 6, 1, [(c.buffer(make_grass().tobytes()), "4f 4f/i", "a", "b")])
        self.v_ribbon = strips(self.p_ribbon, 220, 2)
        grains = make_grains(field)
        self.grains = len(grains)
        self.v_grain = c.vertex_array(self.p_grain, [(c.buffer(grains.tobytes()), "4f 4f", "a", "b")])

        def texture(w, h):
            t = c.texture((w, h), 4, dtype="f2")
            t.filter = (moderngl.LINEAR,) * 2
            t.repeat_x = t.repeat_y = False
            return t
        self.hdr, self.ray = texture(W, H), texture(W // 2, H // 2)
        self.mip = [texture(W >> i, H >> i) for i in range(1, 8)]
        self.blur = [texture(W >> i, H >> i) for i in range(1, 7)]
        self.f_hdr, self.f_ray = c.framebuffer([self.hdr]), c.framebuffer([self.ray])
        self.f_mip, self.f_blur = [c.framebuffer([t]) for t in self.mip], [c.framebuffer([t]) for t in self.blur]
        self.f_ms = c.framebuffer([c.renderbuffer((W, H), 4, samples=8, dtype="f2")],
                                  c.depth_renderbuffer((W, H), samples=8))
        self.f_out = c.framebuffer([c.texture((W, H), 4, dtype="f1")])
        self.shade = c.depth_texture((2048, 2048))
        self.shade.compare_func, self.shade.filter = "<=", (moderngl.LINEAR,) * 2
        self.shade.repeat_x = self.shade.repeat_y = False
        self.f_shade = c.framebuffer(depth_attachment=self.shade)

    @staticmethod
    def put(p, **k):
        for n, v in k.items():
            if n in p:
                p[n].value = v

    def quad(self, p):
        self.full[p].render(moderngl.TRIANGLES, vertices=3)

    def finish(self, post):
        """light shafts, bloom, tone mapping, read back"""
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        src = self.hdr
        for tex, fb in zip(self.mip, self.f_mip):
            fb.use()
            src.use(0)
            self.put(self.p_down, S=0)
            self.quad(self.p_down)
            src = tex
        self.f_ray.use()
        self.mip[1].use(0)
        self.put(self.p_rays, S=0, AT=post["AT"])
        self.quad(self.p_rays)
        for i in range(5, -1, -1):
            self.f_blur[i].use()
            src.use(0)
            self.mip[i].use(1)
            self.put(self.p_up, S=0, B=1, K=.62)
            self.quad(self.p_up)
            src = self.blur[i]
        self.f_out.use()
        self.hdr.use(0)
        src.use(1)
        self.ray.use(2)
        self.put(self.p_final, S=0, B=1, R=2, **post)
        self.quad(self.p_final)
        return np.frombuffer(self.f_out.read(components=3), "u1").reshape(H, W, 3)[::-1].copy()

    def view(self, t):
        """everything that changes with time and is the same for the whole picture"""
        turn = 2 * math.pi * t / T_END
        eye = (.10 * math.sin(turn), EYE_Y + .012 * math.sin(2 * turn), DIST - .10 * (1 - math.cos(turn)))

        # the sun and the day
        sx, sy = sun(t)
        (x0, y0), back = sun(t - T_END), float(ease(12.6, 15.8, t))     # below the horizon it returns to where it rises
        sx, sy = sx + (x0 - sx) * back, sy + (y0 - sy) * back
        low = 1 - float(ease(-.01, .07, sy))
        shine = curve(t, (.40, 0.), (.95, .42), (2.4, .72), (4.0, .95), (7.63, 1.), (10.6, .92), (11.6, .5), (12.3, 0.))
        colour = tuple(np.array((1., .63, .21)) * (1 - low) + np.array((1., .50, .13)) * low)
        day = curve(t, (.36, 0.), (1.2, .10), (2.5, .30), (4.0, .52), (5.8, .78), (7.63, .90), (9.4, .84), (10.9, .52),
                    (12.0, .24), (13.3, .05), (14.4, 0.))
        line = curve(t, (0, .14), (.34, .14), (.55, 1.7), (2.2, 1.2), (4.2, .7), (9.4, .6), (11.2, 1.3), (12.4, .9), (14., .22), (15.2, .14))
        glow = curve(t, (0, .05), (.34, .05), (.6, .75), (2.4, .70), (4.4, .40), (9.4, .45), (11.3, .95), (12.5, .60), (14., .10), (15.2, .05))
        spread = curve(t, (.34, .30), (.36, .012), (1.7, .40), (3., .8), (12., .8), (14.5, .30)) if t > .36 else .30
        spread = .30 + (spread - .30) * float(ease(.36, .44, t))

        # the light of the arc follows its head
        x = t if t < 8 else t - T_END
        head = [float(np.interp(min(x, T_HIT + .02), np.linspace(-5, 1.4, 1024), self.table[:, k])) for k in range(3)]
        q = t - T_HIT
        lamp = curve(x, (-3.6, 0.), (-1.6, .55), (-.6, .8), (0, 1.1), (T_HIT - .08, 1.5), (T_HIT + .3, .7), (1.6, 0.))
        flash = math.exp(-q / .16) * float(ease(-.05, .02, q)) if -.05 < q < 1.8 else 0.

        beat = sum(a * float(ease(0, .12, t - b)) * math.exp(-max(t - b, 0) / .65) for b, a in zip(BEATS, (.5, .4, .8)))
        heart = curve(t, (.8, 0.), (1.7, 1.15), (3.4, .60), (9.8, .55), (11.6, 1.0), (13.3, 0.)) + .6 * beat
        s = t - BEATS[2]
        vein = -.25 + 1.45 * float(ease(0, 1.25, s)) if s > 0 else -.3
        veins = curve(s, (-.02, 0.), (.15, 1.), (1.0, .9), (2.0, .30), (3.4, 0.))
        dew = curve(t, (0, 1.), (3.6, 1.), (6.4, 0.), (13.6, 0.), (15.4, 1.))
        ray = curve(t, (.5, 0.), (1.4, .50), (4.0, .75), (7.63, 1.15), (8.8, 1.05), (10.9, .75), (12.1, 0.)) + .35 * beat * (t > 4)
        for p in self.scene_programs:
            self.put(p, T=t, EYE=eye, FOC=1 / TAN, ASP=W / H, SHY=SHIFT, LP=tuple(head), LI=lamp, S=(sx, sy), SI=shine, SC=colour,
                     D=day, HEART=heart, VEIN=vein, VI=veins, DEW=dew, LINE=line, GLOW=glow, SPREAD=spread, SHADOW=3)

        def screen(x, y):
            return .5 + x / TAN / (W / H) / 2, .5 + ((y + .0035) / TAN + SHIFT) / 2
        return dict(AT=screen(sx, sy), FLASH=(*screen(-.10, .0), flash), SC=colour, RAY=ray * 1.4, D=day, HIT=q / .34, DRIFT=t * .16)

    def render(self, t):
        c, post = self.ctx, self.view(t)
        c.disable(moderngl.BLEND | moderngl.CULL_FACE)
        c.enable(moderngl.DEPTH_TEST)
        self.f_shade.use()
        self.f_shade.clear(depth=1.)
        if .3 < t < 12.6:
            self.v_shadow.render(moderngl.TRIANGLES, instances=38)
        self.f_ms.use()
        self.f_ms.clear(0, 0, 0, 0, depth=1.)
        c.disable(moderngl.DEPTH_TEST)
        self.quad(self.p_sky)
        c.enable(moderngl.DEPTH_TEST)
        self.shade.use(3)
        for first, n, petals, strands in self.groups:
            for v, p, per in ((petals, self.p_petal, 38), (strands, self.p_strand, 91)):
                self.put(p, BASE=first)
                v.render(moderngl.TRIANGLES, instances=n * per)
        self.v_grass.render(moderngl.TRIANGLES, instances=GRASS)
        c.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        c.blend_func = moderngl.ONE, moderngl.ONE
        self.f_ms.depth_mask = False
        self.v_grain.render(moderngl.POINTS)
        for mode, count in ((0, 1), (1, 5)):
            self.put(self.p_ribbon, MODE=mode)
            self.v_ribbon.render(moderngl.TRIANGLES, instances=count)
        self.f_ms.depth_mask = True
        c.copy_framebuffer(self.f_hdr, self.f_ms)
        return self.finish(post)


# --------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,1.2,7.4")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sc, times = Scene(), moments()
    print(f"ready in {time.perf_counter() - t0:.1f}s, {sc.gpu}")

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        for s in sorted(float(v) for v in args.snap.split(",")):
            p = os.path.join(args.out, f"blue_lily_{s:05.2f}.png")
            im = sc.render(times[round(s * FPS) % FRAMES])
            pygame.image.save(pygame.image.frombuffer(im.tobytes(), (W, H), "RGB"), p)
            print(f"saved {p}")
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t1 = time.perf_counter()
        for i, t in enumerate(times):
            proc.stdin.write(sc.render(t).tobytes())
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{FRAMES / FPS:.1f} s", end="", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("ffmpeg failed")
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    pygame.init()
    scale = args.scale or min(1.0, (pygame.display.Info().current_h - 120) / H)
    win = pygame.display.set_mode((int(W * scale), int(H * scale)))
    pygame.display.set_caption("blue lily")
    clock = pygame.time.Clock()
    start = time.perf_counter()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        im = sc.render(times[int((time.perf_counter() - start) * FPS) % FRAMES])
        surf = pygame.image.frombuffer(im.tobytes(), (W, H), "RGB")
        win.blit(pygame.transform.smoothscale(surf, win.get_size()), (0, 0))
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
