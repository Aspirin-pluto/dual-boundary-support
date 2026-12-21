"""Matched compute and matched price. Neither branch is selected per category."""
from reserve import reserve
def contrast(*args):
 yield 'RQuad',next(reserve(*args))[1]
