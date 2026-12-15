"""An uncleared canvas keeps its trail while an offscreen Graphics draws several times a frame."""
from processing_py import *

g = None
x = 20


def setup():
    global g
    size(400, 200)
    background(0, 0, 0)
    g = create_graphics(64, 64)


def draw():
    global x
    for _ in range(5):
        g.begin_draw()
        g.background(255, 0, 0)
        g.end_draw()
    no_stroke()
    fill(0, 220, 255)
    circle(x, 100, 16)
    x += 12


run()
