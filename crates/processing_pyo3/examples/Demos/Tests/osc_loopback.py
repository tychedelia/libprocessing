from time import monotonic

from processing_py import *
from processing_py.osc import Osc


def setup():
    global sender, receiver, deadline
    size(100, 100)
    sender, receiver = Osc(), Osc()
    deadline = monotonic() + 3
    for i in range(3):
        sender.send("127.0.0.1", receiver.port, "/ping", i)
    while receiver.available() < 3:
        assert monotonic() < deadline, "OSC input timed out"


def osc_event(endpoint, msg):
    if endpoint is receiver:
        assert msg.port == sender.port and msg.args == [0]
        assert next(iter(receiver)).args == [1]
        assert [m.args for m in receiver.read()] == [[2]]
        receiver.send(msg.host, msg.port, "/pong")
    else:
        assert endpoint is sender and msg.address == "/pong"
        assert msg.port == receiver.port
        sender.stop()
        receiver.stop()
        exit_sketch()


def draw():
    assert monotonic() < deadline, "OSC reply timed out"


run(hot_reload=False)
