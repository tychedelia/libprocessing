"""A graphics edited by set and read by another before it presents: a white square on blue, twice."""
from processing_py import *

a = None
b = None


def setup():
    global a, b
    size(300, 160)
    a = create_graphics(40, 40)
    b = create_graphics(40, 40)


def draw():
    background(40)

    a.begin_draw()
    a.background(0, 0, 255)
    a.end_draw()

    a.begin_draw()
    for y in range(15, 25):
        for x in range(15, 25):
            a.set(x, y, color(255))
    b.begin_draw()
    b.background(0)
    b.image(a, 0, 0)
    a.end_draw()
    b.end_draw()

    image(a, 20, 20, 120, 120)
    image(b, 160, 20, 120, 120)


run()
