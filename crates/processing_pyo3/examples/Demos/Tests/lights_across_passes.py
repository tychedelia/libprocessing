"""Lights across passes: all three spheres are lit from the right."""
from processing_py import *

g = None
g_lamp = None
h = None
h_lamp = None


def look(target):
    target.camera_position(0.0, 0.0, 150.0)
    target.camera_look_at(0.0, 0.0, 0.0)


def setup():
    global g, g_lamp, h, h_lamp
    size(600, 200)
    g = create_graphics(200, 200)
    g.mode_3d()
    g_lamp = g.create_point_light((1.0, 1.0, 1.0), reach=80.0, range=300.0, radius=0.5)
    g_lamp.position(60.0, 0.0, 60.0)
    h = create_graphics(200, 200)
    h.mode_3d()
    h_lamp = h.create_point_light((1.0, 1.0, 1.0), reach=80.0, range=300.0, radius=0.5)
    h_lamp.position(60.0, 0.0, 60.0)


def draw():
    background(20)

    for x in (0, 200):
        g.begin_draw()
        g.background(20)
        look(g)
        g.no_stroke()
        g.fill(230)
        g.light(g_lamp)
        g.sphere(40.0)
        g.end_draw()
        image(g, x, 0, 200, 200)

    h.begin_draw()
    h.background(20)
    look(h)
    h.no_stroke()
    h.fill(230)
    h.light(h_lamp)
    h.get(0, 0)
    h.sphere(40.0)
    h.end_draw()
    image(h, 400, 0, 200, 200)


run()
