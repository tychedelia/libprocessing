"""Two element writes after a draw: three points on top, the outer two below."""
from processing_py import *

p = None
position = None


def setup():
    global p, position
    size(300, 200)
    p = create_particles(3, attributes=[Attribute.position()])
    position = p.buffer("position")


def draw():
    background(40)
    stroke(255)
    position.write([[75.0, 50.0, 0.0], [150.0, 50.0, 0.0], [225.0, 50.0, 0.0]])
    particles(p)
    position[0] = [75.0, 150.0, 0.0]
    position[2] = [225.0, 150.0, 0.0]
    particles(p)


run()
