"""One image file loaded twice, edited through the second after drawing the first: the logo, then the logo with a red square."""
from processing_py import *

first = None
second = None
original = None


def setup():
    global first, second, original
    size(400, 200)
    first = load_image("images/logo.png")
    second = load_image("images/logo.png")
    original = first.load_pixels()


def draw():
    background(40)
    second.update_pixels(original)
    image(first, 10, 10, 180, 180)
    for y in range(120):
        for x in range(120):
            second.set(x, y, color(255, 0, 0))
    image(first, 210, 10, 180, 180)


run()
