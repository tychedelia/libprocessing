"""A light used, moved and used again: left sphere lit on its right, right sphere from both sides."""
from processing_py import *

lamp = None


def setup():
    global lamp
    size(400, 200)
    mode_3d()
    lamp = create_point_light((1.0, 1.0, 1.0), reach=80.0, range=300.0, radius=0.5)


def draw():
    camera_position(0.0, 0.0, 300.0)
    camera_look_at(0.0, 0.0, 0.0)
    background(20)
    no_stroke()
    fill(230)

    lamp.position(-40.0, 0.0, 30.0)
    light(lamp)
    push_matrix()
    translate(-90.0, 0.0, 0.0)
    sphere(40.0)
    pop_matrix()

    lamp.position(140.0, 0.0, 30.0)
    light(lamp)
    push_matrix()
    translate(90.0, 0.0, 0.0)
    sphere(40.0)
    pop_matrix()


run()
