"""A filter applied after end_draw: magenta."""
from processing_py import *

g = None


def setup():
    global g
    size(160, 160)
    g = create_graphics(40, 40)


def draw():
    background(40)
    g.begin_draw()
    g.background(0, 255, 0)
    g.end_draw()
    g.filter(INVERT)
    image(g, 20, 20, 120, 120)


run()
